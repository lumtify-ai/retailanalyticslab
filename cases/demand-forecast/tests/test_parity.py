"""Parity with the Turkish edition (`pytest -m parity`; needs the Turkish repository next to this one; about 25 minutes).

The English edition makes no full run of this case (seventy-five runs of the chain). These tests show that the ported code is the
Turkish code:

- on the SMALL world (20 stores and the online channel, built by the generator with its own seed; `small_world.py`) both editions run
  the whole case, each on its own tables: every read of the published tables, the rebuilt demand and what is learnt on each of the
  four decision days, the monthly budget with its tree model, the hidden demand, every arm's buy and multipliers, every run of the
  chain (15 arms on two paths) and the whole analysis. The two results are the same record, exactly, after the Turkish names are put
  in English (`turkish_run.translate`); and so are the two reports, line by line by their numbers;
- the Turkish full run, read through `turkish_run.py`, prints the Turkish report's numbers line by line.

**One thread.** With its own threads DuckDB adds up rows in an order that changes from run to run, so "exact" is shown where the
order is fixed: both editions read their tables on a connection with one thread.

**Two paths.** The editions are compared on paths 0 and 1 (the first has the generator's own stream of customers, the second a seeded
one).

**Resuming.** Each run of the chain is a file named by its arm, path and a digest of its multipliers and of the code. With
`LUMODA_DF_PARITY_WORK` set to a folder, both editions keep their runs there, and a run that was interrupted goes on from the runs
already made; without it everything is made afresh in a temporary folder.

The Turkish code is imported from its repository and writes nothing there: its output folders, its cache of runs and its connection
are pointed at the test's folder.
"""

import contextlib
import io
import json
import math
import os
import re
import sys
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
COLUMNS = {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "df_column"}
#: The text columns of the case's frames: Turkish column → the published (table, column) whose values it holds.
PUBLISHED = {"option_id": ("urun", "option_id"), "urun_id": ("urun", "urun_id"), "sezon": ("urun", "sezon_kodu"), "alt": ("urun", "alt_kategori"),
             "ust": ("urun", "ust_kategori"), "beden": ("urun", "beden"), "magaza": ("magaza", "magaza_id"), "line": ("urun", "line"),
             "segment": ("urun", "fiyat_segmenti"), "renk": ("urun", "renk"), "kumas": ("urun", "kumas"), "kalip": ("urun", "kalip"),
             "desen": ("urun", "desen"), "cinsiyet": ("urun", "cinsiyet"), "tip": ("magaza", "tip"), "bolge": ("magaza", "bolge")}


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
    """A Turkish frame column's English name: the case's own (`df_column`), or else the published column's."""
    return COLUMNS.get(column) or (G.column(*PUBLISHED[column]) if column in PUBLISHED else column)


def same_values(a: pd.Series, b: pd.Series, column: str) -> None:
    if column in PUBLISHED:
        assert [G.value(*PUBLISHED[column], v) for v in a] == list(b), column
    else:
        assert a.dtype == b.dtype and np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=a.dtype.kind in "fM"), column


def same_frame(tr: pd.DataFrame, en: pd.DataFrame) -> None:
    """The Turkish frame is the English one: the same columns under their English names, the same rows in the same order, every
    number exactly, every label through the glossary."""
    assert [english(c) for c in tr.columns] == list(en.columns) and len(tr) == len(en)
    for c in tr.columns:
        same_values(tr[c], en[english(c)], c)


def same_series(tr: pd.Series, en: pd.Series, index: str = "alt") -> None:
    """A series by subcategory (or another published label): the same labels in the same order, the same numbers."""
    assert [G.value(*PUBLISHED[index], v) for v in tr.index] == list(en.index)
    assert np.array_equal(tr.to_numpy(), en.to_numpy(), equal_nan=True)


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
    import perakende_veri.v4.dunya as generator
    from perakende_veri.v4.magaza import Olcek
    from talep_tahmini import analiz, hakem, oyun, sabitler, simulasyon, veri

    from demand_forecast import constants, data, engine, game, referee
    work = os.environ.get("LUMODA_DF_PARITY_WORK")
    out, m = Path(work) if work else tmp_path_factory.mktemp("editions"), monkeypatch_module
    caches = (hakem.gercek_talep, oyun.alimlar, referee.true_demand, game.buys, engine._lumoda)
    for f in caches:
        f.cache_clear()
    build = generator.dunya_kur

    def small_world(olcek=Olcek.KUCUK, **k):       # the Turkish case builds the full world by default; here the SMALL one
        return build(olcek, **k)
    m.setattr(generator, "dunya_kur", small_world)
    m.setattr(simulasyon, "dunya_kur", small_world)
    m.setitem(engine.SCALES, "full", Olcek.KUCUK)
    m.setattr(sabitler, "YOLLAR", PATHS)
    m.setattr(constants, "PATHS", PATHS)
    m.setattr(simulasyon.kos, "__defaults__", (out / "tr" / "runs",))
    for module in (hakem, oyun, analiz):
        m.setattr(module, "CIKTI", out / "tr")
    m.setattr(oyun, "ALIMLAR", out / "tr" / "alimlar.json")
    m.setattr(veri, "baglan", lambda *_: one_thread(small["tr"], small["tr_tables"]))
    m.setattr(engine, "RUNS", out / "en" / "runs")
    for module in (referee, game):
        m.setattr(module, "OUTPUT", out / "en")
    m.setattr(data, "connect", lambda *_: one_thread(small["en"], small["en_tables"]))
    (out / "tr").mkdir(parents=True, exist_ok=True)
    yield out / "tr", out / "en"
    for f in caches:
        f.cache_clear()


@pytest.fixture(scope="module")
def connections(editions):
    from talep_tahmini import veri

    from demand_forecast import data
    return veri.baglan(), data.connect()


@pytest.fixture(scope="module")
def analysed(editions, monkeypatch_module):
    """Both editions' whole analysis on the SMALL world (every run of the chain is made on the way)."""
    from talep_tahmini import analiz

    from demand_forecast import analysis
    monkeypatch_module.setattr(sys, "argv", ["analysis"])
    with contextlib.redirect_stdout(Captured()):
        analiz.main()
        analysis.main([])
    return editions


def test_the_reads_of_the_published_tables_are_the_same(connections):
    from talep_tahmini import sabitler, veri

    from demand_forecast import constants, data
    tr, en = connections
    assert sabitler.KARAR == constants.DECISION and sabitler.ONCEKI == constants.PREVIOUS and sabitler.AYLAR == constants.MONTHS
    for season, T in constants.DECISION.items():
        closed = data.closed_seasons(en, T)
        assert veri.kapanan_sezonlar(tr, T) == closed
        same_frame(veri.pencere_hucreleri(tr, closed, T), data.window_cells(en, closed, T))
        same_frame(veri.ilk_alim(tr, [*closed, season]), data.initial_buy(en, [*closed, season]))
        same_frame(veri.option_bilgisi(tr, [*closed, season]), data.option_info(en, [*closed, season]))
        a, b = veri.magazalar(tr, T), data.stores(en, T)
        same_frame(a, b)
        days = pd.date_range("2023-01-01", "2025-12-31")
        assert np.array_equal(veri.acik_mi(a, days), data.is_open(b, days))
        for gross in (False, True):
            same_frame(veri.gunluk_satis(tr, T, gross), data.daily_sales(en, T, gross))
    assert len(closed) >= 4 and len(data.window_cells(en, closed, T)) > 10_000 and len(b) > 15
    a, b = veri.mfp(tr), data.mfp(en)
    assert [english(c) for c in a.columns] == list(b.columns) and len(b) > 100
    assert list(a["ay"]) == list(b["month"]) and list(a["kanal"]) == list(b["channel"]) and np.array_equal(a["adet"].to_numpy(), b["units"].to_numpy())
    assert [G.value("urun", "ust_kategori", v) for v in a["ust"]] == list(b["category"])


def test_what_is_learnt_on_each_decision_day_is_the_same(connections):
    from talep_tahmini import tahmin

    from demand_forecast import constants, forecast
    tr, en = connections
    for season in constants.DECISION:
        a, b = tahmin.ogren(tr, season), forecast.learn(en, season)
        same_frame(a.gecmis, b.history)
        same_frame(a.optionlar, b.options)
        same_series(a.ilk, b.initial)
        assert (a.sezon, a.T, a.buyume, a.olculdu) == (b.season, b.T, b.growth, b.measured)
        for arm_tr, arm_en in zip(tahmin.YONTEMLER + tuple(tahmin.DUZ), forecast.METHODS + tuple(forecast.FLAT), strict=True):
            assert turkish_run.key(arm_tr) == arm_en
            same_series(tahmin.tahmin(arm_tr, a), forecast.forecast(arm_en, b))
        assert len(b.history) > 40 and (b.history["demand"] >= b.history["sales"] - 1e-9).all() and b.history["demand"].sum() > 1.02 * b.history["sales"].sum()
    assert [turkish_run.key(k) for k in tahmin.KOLLAR] == list(forecast.ARMS)


def test_the_monthly_budget_is_the_same(connections):
    from talep_tahmini import aylik

    from demand_forecast import constants, monthly
    tr, en = connections
    assert [turkish_run.key(k) for k in aylik.ADIMLAR] == list(monthly.STEPS)
    measured = []
    for season in constants.DECISION:
        a, b = aylik.Butce(tr, season), monthly.Budget(en, season)
        assert [G.value("urun", "ust_kategori", v) for v in a.ust] == b.categories and a.ay == b.months
        assert (a.esneklik, a.bf, a.buyume, a.olculdu) == (b.elasticity, b.black_friday, b.growth, b.measured)
        assert np.array_equal(a.buyume_gunluk.to_numpy(), b.growth_daily.to_numpy())
        for step_tr, step_en in zip(aylik.ADIMLAR, monthly.STEPS):
            assert np.array_equal(a.adimlar[step_tr], b.steps[step_en]), (season, step_en)
        assert np.array_equal(a.magaza_dv, b.stores_by_kind)
        assert np.array_equal(a.agac(), b.tree()), season
        assert np.array_equal(aylik.gercek(tr, a), monthly.actual(en, b)) and np.array_equal(aylik.plan(tr, a), monthly.plan(en, b))
        assert aylik.gereken_buyume_dv(tr, a) == monthly.needed_growth_by_kind(en, b)
        assert b.steps["growth"].sum() > 1000 and b.tree().sum() > 1000 and monthly.plan(en, b).sum() > 1000 and b.elasticity > 0.5
        measured.append(b.measured)
    assert True in measured and False in measured


def test_the_referee_knows_the_same_demand(editions):
    from talep_tahmini import hakem

    from demand_forecast import constants, referee
    same_frame(hakem.gercek_talep(), referee.true_demand())
    for season in constants.DECISION:
        for column_tr, column_en in (("gercek", "true_demand"), ("liste", "ticket"), ("plan", "plan")):
            same_series(hakem.kategori(season, column_tr), referee.category(season, column_en))
    d = referee.true_demand()
    assert len(d) > 100 and (d["true_demand"] >= d["ticket"] - 1e-9).all() and d["true_demand"].sum() > 1.01 * d["ticket"].sum()


def test_every_arm_buys_the_same_and_multiplies_the_same_options(editions):
    from talep_tahmini import oyun, tahmin

    from demand_forecast import forecast, game
    tr, en = oyun.alimlar(), game.buys()
    assert differences(turkish_run.translate(tr), en) == []
    changed = {}
    for arm_tr, arm_en in zip(tahmin.KOLLAR, forecast.ARMS, strict=True):
        a, b = oyun.carpan(arm_tr), game.multiplier(arm_en)
        if a is None:
            assert b is None and arm_en == "lumoda"
            continue
        assert [G.value("urun", "option_id", o) for o in a] == list(b) and list(a.values()) == list(b.values()), arm_en
        changed[arm_en] = float(np.abs(np.array(list(b.values())) - 1).mean())
    assert min(changed.values()) > 0.02 and len(changed) == 14, changed


def test_every_run_of_the_chain_is_the_same(analysed):
    from talep_tahmini import oyun, tahmin

    from demand_forecast import forecast, game
    for path in PATHS:
        for arm_tr, arm_en in zip(tahmin.KOLLAR, forecast.ARMS, strict=True):
            same_frame(oyun.kos(arm_tr, path), game.run(arm_en, path))
    more, lumoda = game.run("x130", 1), game.run("lumoda", 1)
    assert len(more) > 300 and more["initial"].sum() > 1.05 * lumoda["initial"].sum() and more["revenue"].sum() != lumoda["revenue"].sum()
    assert game.run("lumoda", 0)["sold"].sum() != lumoda["sold"].sum()


def test_the_whole_analysis_is_the_turkish_one(analysed):
    tr_out, en_out = analysed
    tr = turkish_run.translate(json.loads((tr_out / "analiz.json").read_text(encoding="utf-8")))
    en = json.loads((en_out / "analysis.json").read_text(encoding="utf-8"))
    assert differences(tr, en) == []
    assert list(en) == ["rebuilding", "returns", "example", "promotion_days", "budget", "budget_total", "category", "money"]
    assert en["money"]["arm"]["x130"]["closed"]["net"]["n"] == len(PATHS) and en["money"]["arm"]["bias"]["closed"]["net"]["median"] != 0
    assert len(en["money"]["pairs"]) == 17 and len(en["money"]["pairs_whole"]) == 6 and len(en["rebuilding"]) == 5


def test_the_two_reports_of_the_small_run_have_the_same_numbers(analysed, monkeypatch):
    import rapor
    tr_out, en_out = analysed
    monkeypatch.setattr(rapor, "CIKTI", tr_out)
    tr = printed(rapor.main)
    en = printed(report.report, report.read(en_out))
    assert different_lines(tr, en) == [] and len(en.splitlines()) > 300
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en)


def test_the_full_run_gives_the_numbers_of_the_turkish_report(tmp_path):
    source = turkish_run.TR_CASE / "cikti"
    if not all((source / f).exists() for f in ("analiz.json", "rapor.txt")):
        pytest.skip(f"no Turkish run at {source}")
    en = printed(report.report, report.read(turkish_run.convert(source, tmp_path)))
    assert different_lines((source / "rapor.txt").read_text(encoding="utf-8"), en) == []
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en) and len(en.splitlines()) == 458
