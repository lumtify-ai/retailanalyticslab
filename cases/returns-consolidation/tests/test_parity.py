"""The ported code equals the Turkish code on the toy warehouse: same numbers, exactly, after translating names.

    ..\\..\\.venv\\Scripts\\python -m pytest -q -m parity

    toy world      the English toy tables are the Turkish toy tables, translated through the glossary
    plans          every arm with every K the run measures: the same carton plan row by row, the same trips
    mixed ids      the same on a toy with closed stores' returns in every colour and size, where the order of the return ids decides the cartons
    the run        every block of the runner on toy windows: every JSON file has the same shape and the same numbers (digests of code and data differ and are
                   left out)
    report         both reports printed from that run and from the run with its hours changed, line by line: the same sections, the same number of lines, the
                   same numbers on every line
    demo           the demo file built from the run

Both cases run in this process against the same pinned generator. The Turkish case is `LUMODA_TR_RC_CASE` (default
../perakendeanalitigi/vakalar/iade-kolileme next to this repo); without it the tests skip.
"""

import copy
import dataclasses
import json
import re
import types
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import report
import scenarios
import site_demo
import toy
from returns_consolidation import arms, constants, engine, inputs, measure, runner, selection
from returns_consolidation.engine import _pe

pytestmark = pytest.mark.parity

ARM = {tr: en for tr, en in zip(  # the arms' codes, Turkish → English (glossary/library.tsv, kind `rc_arm`)
    [r["name_tr"] for r in _pe._G.rows("library.tsv") if r["kind"] == "rc_arm"],
    [re.sub(r"^r(?=\d)", "R", r["name_en"]) for r in _pe._G.rows("library.tsv") if r["kind"] == "rc_arm"])}


@pytest.fixture(scope="module")
def tr(turkish_case):
    """The Turkish modules under one name; `toy` is its toy warehouse."""
    import oyuncak
    import rapor
    import senaryolar
    from iade_opt import girdi, kollar, kosucu, olcu, sabitler, secim
    from test_kosucu import _adlar, _karistir
    return types.SimpleNamespace(toy=oyuncak.oyuncak_veri(), girdi=girdi, kollar=kollar, kosucu=kosucu, olcu=olcu, sabitler=sabitler, secim=secim, rapor=rapor,
                                 senaryolar=senaryolar, names=_adlar, shuffled=_karistir)


def _id(value: str) -> str:
    """The toy's return ids have a form of their own in the Turkish toy."""
    return toy.return_id(int(value[2:]))


def in_english(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """A Turkish frame in English."""
    names, kinds = _pe._columns(table), {r["column_tr"]: r["domain"] for r in _pe._G.rows("value_columns.tsv") if r["table_tr"] == table and r["form"] in ("id", "value")}
    return df.assign(**{c: _pe._translate(df[c], lambda v, k: _id(v) if k == "return_id" and re.fullmatch(r"O-\d{6}", v) else _pe._english_value(v, k), kinds[c])
                        for c in df if c in kinds}).rename(columns=names)


def test_the_toy_worlds_are_the_same(tr, toy_world):
    assert toy_world.seed == tr.toy.tohum
    assert {engine._TABLES[name] for name in toy_world.tables} == set(tr.toy.tablolar)
    for name, b in toy_world.tables.items():
        a = in_english(tr.toy.tablolar[engine._TABLES[name]], engine._TABLES[name])
        assert set(a.columns) == set(b.columns)
        pd.testing.assert_frame_equal(a[b.columns], b, check_exact=True)


def test_the_arms_and_the_constants_are_the_same(tr):
    assert [ARM[name] for name in tr.kollar.KOLLAR] == list(arms.ARMS)
    value = {r["name_tr"]: r["name_en"] for r in _pe._G.rows("library.tsv") if r["kind"] == "rc_value"}
    for a, b in zip(tr.kollar.KOLLAR.values(), arms.ARMS.values()):
        assert (_pe._english_value(a.koli, "carton_type"), value[a.ayirma], value[a.kapanis], a.rezerv, a.araba, a.acik) == (b.carton, b.sorting, b.closing, b.reserve, b.cart, b.open)
    code = {r["name_tr"]: r["note"].partition("in code ")[2].rstrip(")") for r in _pe._G.rows("library.tsv") if r["kind"] == "rc_constant" and r["note"].startswith("returns consolidation: sabitler")}
    skipped = {"IADE_NOKTASI", "PLAN_SUTUNLARI", "KOL_MODULLERI", "OLCUM_MODULLERI"}  # names, not numbers
    for name_tr, name in code.items():
        if name_tr not in skipped:
            assert getattr(tr.sabitler, name_tr) == getattr(constants, name), name


# --- the arms ---


def assert_same_plans(tr, a, b, english_id, K_values=(2, 4, 8, 12, 16, 24, 32)) -> int:
    """Every arm on both inputs: plan, trips, measure → the number of plans compared."""
    n, days = 0, pd.date_range("2023-08-16", "2023-08-25")
    data_tr, data = a, b
    a, b = tr.girdi.hazirla(a, days), inputs.prepare(b, days)
    assert [english_id(x) for x in a.iade.iade_id] == b.returns.return_id.tolist()
    for (code_tr, arm_tr), arm in zip(tr.kollar.KOLLAR.items(), arms.ARMS.values(), strict=True):
        for K in K_values if arm.zoned else (None,):
            p_tr, p = tr.kollar.plan(arm_tr, a, K), arms.plan(arm, b, K)
            assert [english_id(x) for x in p_tr.iade_id] == p.return_id.tolist(), (code_tr, K)
            for c_tr, c in (("tarih", "date"), ("koli_no", "carton_no"), ("adet", "units"), ("parti", "batch"), ("bolge", "sort_zone")):
                assert p_tr[c_tr].tolist() == p[c].tolist(), (code_tr, K, c)
            assert p_tr.hedef_lokasyon_id.tolist() == p.target_location_id.tolist()  # reserve slots keep their R prefix
            x = [(t.gun, t.parti, [(k.no, k.bolge, k.parti, k.adet, k.hedef[1:], [z[1:] for z in k.gozler]) for k in t.koliler]) for t in tr.kollar.turlar(arm_tr, p_tr, a)]
            y = [(t.day, t.batch, [(k.no, k.zone, k.batch, k.units, k.target[1:], [z[1:] for z in k.slots]) for k in t.cartons]) for t in arms.trips(arm, p, b)]
            assert x == y, (code_tr, K)
            m_tr = dataclasses.asdict(tr.olcu.olc(arm_tr, data_tr, a, K, days))
            m = dataclasses.asdict(measure.measure(arm, data, b, K, days))
            assert list(leaves(m_tr)) == list(leaves(m)), (code_tr, K)
            n += 1
    return n


def test_every_arm_gives_the_same_plan(tr, toy_world):
    assert assert_same_plans(tr, tr.toy, toy_world, _id) == len(arms.ARMS) + 6 * sum(arm.zoned for arm in arms.ARMS.values())


def test_with_closed_stores_and_every_colour(tr, toy_world):
    """Products in several colours and sizes; a third of the returns is the stock of closed stores, whose ids hold the product code: its English text sorts
    differently from the Turkish one."""
    colours, sizes = ["BEJ", "BRD", "SYH", "KRM"], ["L", "M", "S", "XS"]
    renamed = {u: f"MDL{i // 16:04d}-{colours[i % 4]}-{sizes[i // 4 % 4]}" for i, u in enumerate(toy.PRODUCTS)}
    renamed = {_pe._turkish(u, "product_id"): v for u, v in renamed.items()}
    t = {name: d.copy() for name, d in tr.toy.tablolar.items()}
    for d in t.values():
        if "urun_id" in d:
            d["urun_id"] = d.urun_id.map(renamed)
    d = t["iade_gelis"]
    store = d.sort_values("iade_id").groupby(["tarih", "gelis_dk", "urun_id"]).cumcount().reindex(d.index).eq(0) & (np.arange(len(d)) % 3 == 0)
    ids = np.where(store, "K-M007-" + d.tarih.dt.strftime("%Y%m%d") + "-" + d.urun_id, "O-FS" + d.iade_id.str[2:])
    d["iade_id"] = np.where(pd.Series(ids).duplicated(), "O-FS" + d.iade_id.str[2:], ids)
    d["kaynak"] = np.where(d.iade_id.str.startswith("K-"), "kapali_magaza", "online")
    turkish = dataclasses.replace(tr.toy, tablolar=t)
    english = engine.LogisticsData({name: in_english(t[twin], twin) for name, twin in engine._TABLES.items()}, toy_world.seed)
    ids = english.tables["return_arrival"].return_id
    assert ids.str.startswith("CS-").sum() > 50
    # the plain text order is another order
    one = english.tables["return_arrival"].sort_values("return_id")
    assert (np.diff(inputs.return_rank(one.return_id)) < 0).any()
    assert assert_same_plans(tr, turkish, english, lambda v: _pe._english_value(v, "return_id"), (4, 12)) == len(arms.ARMS) + 6


# --- the run ---


@pytest.fixture(scope="module")
def runs(tr, toy_world, tmp_path_factory):
    """Every block of both runners on the short windows → (Turkish runner, English runner); the keys are pinned to the toy data."""
    a = tr.kosucu.Kosucu(tmp_path_factory.mktemp("tr"), isci=0, oku=lambda: tr.toy, y2=tr.shuffled, yayim=None, veri_kimligi="x", adlar=tr.names,
                         pencereler={"kal": toy.SHORT["cal"], "manset": toy.SHORT["headline"]})
    b = toy.make_runner(toy_world, tmp_path_factory.mktemp("en"))
    for block_tr, block in zip(tr.kosucu.BLOKLAR.values(), runner.BLOCKS.values(), strict=True):
        block_tr(a)
        block(b)
    keys_tr, keys = tr.kosucu.anahtarlar, runner.keys
    with pytest.MonkeyPatch.context() as m:
        m.setattr(tr.kosucu, "anahtarlar", lambda identity=None: keys_tr("x"))
        m.setattr(runner, "keys", lambda identity=None: keys("x"))
        yield a, b


def leaves(x, path=""):
    """(depth, value) of the leaves in document order; code and data digests left out."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in ("anahtar", "anahtarlar", "key", "keys"):
                yield from leaves(v, path + "/")
    elif isinstance(x, list):
        yield path, len(x)
        for v in x:
            yield from leaves(v, path + "[")
    else:
        yield path, x if not isinstance(x, str) else str


@pytest.mark.parametrize("file_tr,file_", [("kalibrasyon.json", "calibration.json"), ("kosu.json", "run.json")])
def test_the_run_gives_the_same_numbers(runs, file_tr, file_):
    a, b = (list(leaves(json.loads((folder / name).read_text(encoding="utf-8")))) for folder, name in zip((runs[0].dizin, runs[1].folder), (file_tr, file_)))
    assert len(a) == len(b) > 500
    assert [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y][:5] == []


def test_the_other_slotting_is_the_same(tr):
    """The S2 slotting takes the setting the Turkish case takes; its arms are proven equal in the parity test of the Warehouse Slotting case."""
    from iade_opt import yerlesim_y2
    from returns_consolidation import slotting_s2
    assert (yerlesim_y2.W, yerlesim_y2.ALFA) == (slotting_s2.W, slotting_s2.ALPHA) and (yerlesim_y2.YONTEM, slotting_s2.METHOD) == ("D", "F")


# --- the reports ---

NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def line_numbers(line: str, turkish: bool) -> Counter:
    """The numbers of a report line as a multiset (the order of words differs between the languages)."""
    return Counter(x.translate(str.maketrans(".,", ",.")).replace(",", "") if turkish else x.replace(",", "") for x in NUMBER.findall(line))


def assert_same_report(tr_text: str, en_text: str) -> None:
    a, b = tr_text.splitlines(), en_text.splitlines()
    assert sum(x.startswith("=== ") for x in a) == sum(x.startswith("=== ") for x in b) == 20
    different = [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]
    assert different[:4] == []
    assert len(a) == len(b)


def printed(main, argv: list[str], capsys) -> str:
    code = main(argv)
    c = capsys.readouterr()
    assert code == 0, c.err
    return c.out


def change_tr(tr, k: dict, hours: dict) -> dict:
    """The Turkish run with the totals of some arms changed through their walking (`hours`: arm → total, `s2:arm` in the other slotting)."""
    olcu, kosucu = tr.olcu, tr.kosucu
    for name, total in hours.items():
        x = (k["y2"]["kollar"] if name.startswith("s2:") else k["kollar"])[name.removeprefix("s2:")]
        gap = total - olcu.toplam(olcu.Olcum(**x))
        for y in (x, x["yillik"]["2023"], x["haftalik"]["2023-08-21"]):
            y["yurume_saat"] += gap
        if name == "I4":
            k["K"][str(k["kalibrasyon"]["secilen"]["K"])] = copy.deepcopy(x)
    o = {name: olcu.Olcum(**x) for name, x in k["kollar"].items()}
    k["toplam"] = {name: olcu.toplam(x) for name, x in o.items() if x.ayirma_adet is not None}
    k["berabere"] = dict(zip(("berabere", "nedenler"), tr.secim.berabere(o)))
    k["duyarliliklar"] = tr.secim.duyarliliklar({name: o[name] for name in kosucu.MERDIVEN})
    k["bulma_basabas"] |= {"manset": kosucu._bulma(o), "y2": kosucu._bulma({name: olcu.Olcum(**x) for name, x in k["y2"]["kollar"].items()})}
    return k


def change(k: dict, hours: dict) -> dict:
    """The same change in the English run."""
    for name, total in hours.items():
        x = (k["s2"]["arms"] if name.startswith("s2:") else k["arms"])[ARM[name.removeprefix("s2:")]]
        gap = total - measure.total(measure.Measurement(**x))
        for y in (x, x["yearly"]["2023"], x["weekly"]["2023-08-21"]):
            y["walk_hours"] += gap
        if name == "I4":
            k["K"][str(k["calibration"]["chosen"]["K"])] = copy.deepcopy(x)
    o = {name: measure.Measurement(**x) for name, x in k["arms"].items()}
    k["total"] = {name: measure.total(x) for name, x in o.items() if x.sorted_units is not None}
    k["tie"] = dict(zip(("tie", "reasons"), selection.tie(o)))
    k["sensitivities"] = selection.sensitivities({name: o[name] for name in runner.LADDER})
    k["finding_break_even"] |= {"headline": runner._finding(o), "s2": runner._finding({name: measure.Measurement(**x) for name, x in k["s2"]["arms"].items()})}
    return k


VERY_LARGE_BEST = {"I0_cok_buyuk": 12.0}
A_CANDIDATE_BEST = {"I4": 9.0, "s2:I2": 25.0, "s2:I4": 9.0}
LARGE_BEST = {"I2_buyuk": 11.0, "I4": 17.0, "I3": 17.1, "I2": 19.0, "s2:I4": 30.0}
WITHOUT_A_TIE = {"I4": 13.0, "I3": 15.0, "I2": 18.0}
A_TIE = {"I4": 17.2, "I3": 17.1, "I2": 17.3}


def _runs(tr, runs, hours):
    a, b = (json.loads((folder / name).read_text(encoding="utf-8")) for folder, name in ((runs[0].dizin, "kosu.json"), (runs[1].folder, "run.json")))
    return (a, b) if hours is None else (change_tr(tr, a, hours), change(b, hours))


@pytest.mark.parametrize("hours", [None, VERY_LARGE_BEST, A_CANDIDATE_BEST, LARGE_BEST, WITHOUT_A_TIE], ids=["as it is", "extra large best", "a candidate best", "large best", "no tie"])
def test_the_reports(tr, runs, tmp_path, capsys, hours):
    for name, k in zip(("kosu.json", "run.json"), _runs(tr, runs, hours)):
        (tmp_path / name).write_text(json.dumps(k), encoding="utf-8")
    assert_same_report(printed(tr.rapor.main, ["--kosu", str(tmp_path / "kosu.json")], capsys), printed(report.main, ["--run", str(tmp_path / "run.json")], capsys))


# --- the demo ---


@pytest.mark.parametrize("hours", [None, LARGE_BEST, A_TIE], ids=["as it is", "large best", "a tie"])
def test_the_demo_file_of_the_toy_run(tr, runs, hours):
    """`scenarios.build` on the English run gives the content of the Turkish `senaryolar.py` on the Turkish run, translated by `site_demo.py`.

    The Turkish text about the lead of the large carton has no form for a run in which it has none, so R4 with a Medium carton is never ahead of it here."""
    a, b = _runs(tr, runs, hours)
    turkish = tr.senaryolar.uret(tr.rapor.Veri(a), "x")
    translated = site_demo.translate(turkish)
    site_demo.check(turkish, translated)
    assert translated | {"version": "x"} == scenarios.build(report.Data(b), "x")
