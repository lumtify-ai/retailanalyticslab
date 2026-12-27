"""This case against the Turkish one: the same numbers, exactly.

    ..\\..\\.venv\\Scripts\\python -m pytest -q -m parity

Both editions run in one process on the SMALL world (20 stores and online; all ten events of the case are in it). Nothing is compared
with a tolerance:

- the base run of a path: every kept table, the hidden demand of the event stores and every recorded decision of Lumoda;
- every arm of the grid, main block and sensitivity: the run's tables, its closing stock, the digest of what happened before the
  decision, and the measured row (arm − Lumoda), whose Turkish keys `turkish_run.translate` puts in English;
- the decision moments (`analysis`), Lumoda's own levels, and the other end of every transfer (`other_end`);
- the Turkish full run (its git-ignored `cikti/`): the English report printed from it has the numbers of `rapor.txt`, line by line.
"""

import contextlib
import dataclasses
import io
import re
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import report
import turkish_run
from opening_closing import analysis, constants, engine, game, metrics, other_end
from opening_closing import simulation as sim

pytestmark = pytest.mark.parity
NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")
PATHS = (0, 1)                     # the published demand, and one drawn again
HOOKS = {tr: en for en, tr in engine.HOOKS.items()}
JOBS = [(e.store, arm) for block in ("main", "sensitivity") for e in constants.EVENTS.values() for arm in game.arms(e, block)]


def line_numbers(line: str, turkish: bool) -> Counter:
    return Counter((n.translate(str.maketrans(".,", ",.")) if turkish else n).replace(",", "") for n in NUMBER.findall(line))


def different_lines(tr: str, en: str) -> list[tuple[int, str, str]]:
    a, b = tr.splitlines(), en.splitlines()
    assert len(a) == len(b)
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]


def english_tables(tr: dict) -> dict:
    """A Turkish run's tables under this case's names; the shipment kind in English."""
    out = {}
    for name, (native, columns) in engine.TABLES.items():
        d = tr[native].rename(columns=columns)
        if "kind" in d:
            d = d.assign(kind=d["kind"].cat.rename_categories([engine._SHIPMENT_KIND[x] for x in d["kind"].cat.categories]))
        out[name] = d
    return out


def assert_same_tables(tr: dict, en: dict, label: str) -> None:
    tr = english_tables(tr)
    assert set(tr) == set(en)
    for name in en:
        pd.testing.assert_frame_equal(tr[name].reset_index(drop=True), en[name].reset_index(drop=True), check_exact=True, obj=f"{label} {name}")


def same(a, b) -> bool:
    """Two recorded decisions: arrays, or records of arrays whose fields come in the same order."""
    if dataclasses.is_dataclass(a) or dataclasses.is_dataclass(b):
        x, y = ([getattr(v, f.name) for f in dataclasses.fields(v)] for v in (a, b))
        return len(x) == len(y) and all(same(p, q) for p, q in zip(x, y))
    if isinstance(a, dict):
        return len(a) == len(b) and all(same(p, q) for p, q in zip(a.values(), b.values()))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(p, q) for p, q in zip(a, b))
    if a is None or b is None:
        return a is None and b is None
    x, y = np.asarray(a), np.asarray(b)
    return x.shape == y.shape and x.dtype == y.dtype and bool((x == y).all())


@pytest.fixture(scope="module")
def turkish(turkish_case):
    from acma_kapama import adres, analiz, olcutler, oyun, sabitler
    from acma_kapama import simulasyon
    return SimpleNamespace(other_end=adres, analysis=analiz, metrics=olcutler, game=oyun, constants=sabitler, sim=simulasyon,
                           world=simulasyon.dunya("kucuk"))


@pytest.fixture(scope="module")
def bases(turkish, root):
    return {y: (turkish.sim.taban(y, "kucuk", root / "tr"), sim.base(y, engine.SMALL, root / "en")) for y in PATHS}


def test_the_grid_is_the_turkish_one(turkish):
    tr = turkish.game.izgara(turkish.constants.YOLLAR, ("ana", "duyarlilik"))
    en = game.grid(constants.PATHS, ("main", "sensitivity"))
    assert len(en) == 332 and [(y, turkish_run.value(o.magaza), turkish_run.value(k)) for y, o, k in tr] == [(y, e.store, k) for y, e, k in en]
    for o, e in zip(turkish.constants.OLAYLAR.values(), constants.EVENTS.values(), strict=True):
        assert (turkish_run.value(o.magaza), turkish_run.value(o.ad), o.sezon, o.sezon_ortasi) == (e.store, e.name, e.season, e.mid_season)
        assert {"acilis": "opening", "kapanis": "closure"}[o.tur] == e.kind


def test_the_events_and_windows_are_the_turkish_ones(turkish, w):
    for o, e in zip(turkish.constants.OLAYLAR.values(), constants.EVENTS.values(), strict=True):
        assert turkish.sim.pencere(turkish.world, o) == sim.window(w, e)
        assert turkish.sim.karar_gunu(turkish.world, o) == sim.decision_day(w, e)
        assert turkish.sim.olay_gunu(turkish.world, o) == sim.event_day(w, e)
    assert turkish.sim.veri_sonu() == sim.data_end()


@pytest.mark.parametrize("path", PATHS)
def test_the_base_run_is_the_turkish_one(bases, path):
    tr, en = bases[path]
    assert len(en.tables["sales"]) > 100_000 and len(en.demand) > 10_000
    assert_same_tables(tr.tablo, en.tables, f"base p{path}")
    pd.testing.assert_frame_equal(tr.talep.rename(columns={"gun": "day", "hucre": "cell", "adet": "units"}), en.demand, check_exact=True)
    assert {HOOKS[a] for a in tr.kayit} == set(en.record) == set(sim.REPLAYED)
    for a, record in tr.kayit.items():
        mine = en.record[HOOKS[a]]
        assert list(record) == list(mine) and len(mine) > 50
        assert all(same(record[g], mine[g]) for g in record), a


@pytest.mark.parametrize("store, arm", JOBS)
def test_an_arm_is_the_turkish_one(turkish, bases, w, root, store, arm):
    """The path drawn again for the headline arms and their controls, the published one for the rest: every arm runs once."""
    event, path = constants.EVENTS[store], JOBS.index((store, arm)) % len(PATHS)
    tr_base, base = bases[path]
    o = turkish.constants.OLAYLAR[turkish_run_store(store)]
    name = next(k for k in turkish.game.kollar(o, "ana") + turkish.game.kollar(o, "duyarlilik") if turkish_run.value(k) == arm)
    k_tr = turkish.sim.kol(tr_base, o, name, turkish.game.yuvalar(turkish.world, o, name), root / "tr")
    k = sim.arm(base, event, arm, game.hooks(w, event, arm), root / "en")
    assert (k_tr.bas, k_tr.bit, k_tr.onceki, k_tr.yol) == (k.start, k.end, k.before, k.path)
    assert_same_tables(k_tr.tablo, k.tables, f"{store} {arm}")
    assert same(k_tr.son_stok, k.closing_stock) and same(k_tr.son_depo, k.closing_dc)
    row_tr, row = turkish.metrics.olc(tr_base, k_tr, turkish.world, o), metrics.measure(base, k, w, event)
    assert turkish_run.translate(row_tr) == row and list(turkish_run.translate(row_tr)) == list(row)
    assert all(type(x) is type(y) for x, y in zip(row_tr.values(), row.values()))
    assert turkish_run.translate(turkish.other_end.adres(turkish.world, o, k_tr.tablo["sevkiyat"])) == other_end.other_end(w, event, k.tables["shipments"])


def turkish_run_store(store: str) -> str:
    return "M" + store[1:]


def test_the_season_start_ranges_are_the_turkish_ones(turkish, w):
    for o, e in zip(turkish.constants.OLAYLAR.values(), constants.EVENTS.values(), strict=True):
        if e.kind == constants.OPENING:
            assert turkish_run.translate(turkish.other_end.sezon_basi(turkish.world, o)) == other_end.season_start(w, e)


@pytest.mark.parametrize("path", PATHS)
def test_the_decision_moments_are_the_turkish_ones(turkish, bases, w, monkeypatch, path):
    tr_base, base = bases[path]
    monkeypatch.setattr(turkish.sim, "dunya", lambda *a: turkish.world)
    monkeypatch.setattr(turkish.sim, "taban", lambda y, *a: tr_base)
    tr, en = turkish_run.translate(turkish.analysis.yol_analizi(path)), analysis.analyse(w, base)
    assert tr == en and len(en) == 10
    assert all("need_56" in en[e.store]["moment"] for e in report.OPENINGS) and "scene" in en["S077"]
    assert all({"moment", "decision", "between"} <= set(en[e.store]) for e in report.CLOSURES)


def test_lumodas_levels_are_the_turkish_ones(turkish, bases, w, monkeypatch):
    monkeypatch.setattr(turkish.sim, "dunya", lambda *a: turkish.world)
    monkeypatch.setattr(turkish.sim, "taban", lambda y, *a: bases[y][0])
    monkeypatch.setattr(turkish.constants, "YOLLAR", PATHS)
    monkeypatch.setattr(sim, "world", lambda *a: w)
    monkeypatch.setattr(sim, "base", lambda y, *a: bases[y][1])
    monkeypatch.setattr(constants, "PATHS", PATHS)
    en = analysis.lumoda_levels()
    assert turkish_run.translate(turkish.analysis.lumoda_seviyeleri()) == en
    assert sum(x["demand_seasonal"] for rows in en.values() for x in rows) > 1000


# --- the Turkish full run --------------------------------------------------------------


def printed(main, argv: list[str]) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert main(argv) == 0
    return out.getvalue()


def test_the_full_run_gives_the_numbers_of_the_turkish_report(tmp_path):
    source = turkish_run.TR_CASE / "cikti"
    if not all((source / f).exists() for f in (*turkish_run.FILES, "rapor.txt")):
        pytest.skip(f"no Turkish run at {source}")
    en = printed(report.main, ["--run", str(turkish_run.convert(source, tmp_path))])
    assert different_lines((source / "rapor.txt").read_text(encoding="utf-8"), en) == []
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en) and len(en.splitlines()) == 500
