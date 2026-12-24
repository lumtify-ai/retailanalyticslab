"""The ported code equals the Turkish code on the toy warehouse: same numbers, exactly, after translating names.

    ..\\..\\.venv\\Scripts\\python -m pytest -q -m parity

    toy world      the English toy tables are the Turkish toy tables, translated through the glossary
    plans          every arm with every setting of its grid gives the same plan: same tours, same order of lines, same
                   release moments and priorities
    measurement    the same breakdown of every arm on two paths, key by key in the same order
    the run        every block of the runner on toy windows: `run.json` and `demo.json` have the same shape and the same
                   numbers (digests of code and data differ and are left out)
    report         both reports printed from that run and from the invented run (`fake_run`), line by line: the same
                   sections, the same number of lines, the same numbers on every line

Both cases run in this process against the same pinned generator. The Turkish case is `LUMODA_TR_WP_CASE` (default
../perakendeanalitigi/vakalar/depo-toplama next to this repo); without it the tests skip.
"""

import dataclasses
import json
import re
from collections import Counter

import pandas as pd
import pytest

import report
import scenarios
from warehouse_picking import arms, engine, inputs, measure, runner
from warehouse_picking import constants as s
from warehouse_picking.setting import Setting

pytestmark = pytest.mark.parity

WINDOWS = {"cal": ("2023-03-04", "2023-03-05"), "headline": ("2023-03-06", "2023-03-07")}
WHOLE = ("2023-03-04", "2023-03-07")
K4 = Setting(wave_min=60, last_min=30, evening_wave_min=120, defer_evening=True)
FIELDS = {r["name_tr"]: r["name_en"] for r in engine._G.rows("library.tsv") if r["kind"] == "wp_field"}
SPECIAL = {"BUYUK-STD": "MDL9999-BLK-M"}  # the toy's product that does not fit a cart; its Turkish id is not a glossary id


@pytest.fixture(scope="module")
def tr(turkish_case):
    """The Turkish modules under one name."""
    import types

    import oyuncak
    import rapor
    import sahte_kosu
    from toplama_opt import ayar, girdi, kollar, kosucu, olcu, sabitler
    return types.SimpleNamespace(toy=oyuncak.oyuncak_veri(), ayar=ayar, girdi=girdi, kollar=kollar, kosucu=kosucu, olcu=olcu,
                                 sabitler=sabitler, rapor=rapor, sahte_kosu=sahte_kosu)


@pytest.fixture
def in_english(monkeypatch):
    """`f(df, names, what)`: a Turkish frame in English, the toy's own product id included."""
    published = engine._english_value
    monkeypatch.setattr(engine, "_english_value", lambda v, kind: SPECIAL.get(v) or published(v, kind))
    return engine._to_english


def plain(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype({c: object for c in df if isinstance(df[c].dtype, pd.CategoricalDtype)})


def test_the_toy_worlds_are_the_same(tr, toy, in_english):
    assert toy.seed == tr.toy.tohum
    assert {engine._TABLES[name] for name in toy.tables} == set(tr.toy.tablolar)
    for name, df in toy.tables.items():
        twin = engine._TABLES[name]
        pd.testing.assert_frame_equal(in_english(tr.toy.tablolar[twin], engine._columns(twin), twin), df, check_exact=True)


@pytest.mark.parametrize("name", list(arms.ARMS))
def test_every_plan_and_measurement_is_the_same(name, tr, toy, in_english):
    g_tr, g = tr.girdi.kol_girdisi(tr.toy, *WHOLE), inputs.arm_input(toy, *WHOLE)
    data_tr, data = tr.olcu.pencere_verisi(tr.toy, *WHOLE, 10.0), measure.window_data(toy, *WHOLE, 10.0)
    arm_tr, arm = tr.kollar.KOLLAR[name], arms.ARMS[name]
    for i, (a_tr, a) in enumerate(zip(arm_tr.izgara(), arm.grid(), strict=True)):
        assert {FIELDS[k]: v for k, v in dataclasses.asdict(a_tr).items()} == dataclasses.asdict(a)
        plan_tr, plan = arm_tr.planla(g_tr, a_tr), arm.plan(g, a)
        pd.testing.assert_frame_equal(in_english(plain(plan_tr), engine._PLAN, "plan"), plain(plan), check_exact=True)
        for path in (0, 3) if i % 8 == 0 else ():
            assert list(tr.olcu.ayrintili(plan_tr, data_tr, path).kirilim.values()) == list(measure.detailed(plan, data, path).breakdown.values())


# --- the run ---


def small_grids(monkeypatch, registry: dict, setting, field: dict, settings: str) -> None:
    """Two settings per calibrated arm, so that the whole run takes seconds."""
    k4 = dict(wave_min=60, last_min=30, evening_wave_min=120)
    grids = {"K2": [dict(n=3), dict(n=10)], "K3": [dict(wave_min=30), {}], "K4": [k4 | dict(defer_evening=True), k4 | dict(defer_evening=False)]}
    for name, grid in grids.items():
        new = tuple(setting(**{field[k]: v for k, v in a.items()}) for a in grid)
        monkeypatch.setitem(registry, name, dataclasses.replace(registry[name], **{settings: new}))


@pytest.fixture(scope="module")
def runs(tr, toy, tmp_path_factory):
    """Every block of both runners on the toy windows → (Turkish folder, English folder)."""
    folder_tr, folder = tmp_path_factory.mktemp("tr"), tmp_path_factory.mktemp("en")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(tr.sabitler, "TAM_ORNEK", 3)
        m.setattr(s, "EXACT_SAMPLES", 3)
        small_grids(m, tr.kollar.KOLLAR, tr.ayar.Ayar, {e: t for t, e in FIELDS.items()}, "ayarlar")
        small_grids(m, arms.ARMS, Setting, {e: e for e in FIELDS.values()}, "settings")
        # the "published" table: Lumoda's measurement of the four days on path 0
        (folder_tr / "yayim" / "parquet").mkdir(parents=True)
        k0 = tr.kollar.KOLLAR["K0"].planla(tr.girdi.kol_girdisi(tr.toy, *WHOLE), tr.ayar.Ayar())
        tr.olcu.ayrintili(k0, tr.olcu.pencere_verisi(tr.toy, *WHOLE, 0), 0).tur.to_parquet(folder_tr / "yayim/parquet/toplama_gerceklesen.parquet")
        (folder / "published").mkdir()
        k0 = arms.ARMS["K0"].plan(inputs.arm_input(toy, *WHOLE), Setting())
        measure.detailed(k0, measure.window_data(toy, *WHOLE, 0), 0).tour.to_parquet(folder / "published/picking_actual.parquet")
        a = tr.kosucu.Kosucu(folder_tr, isci=0, oku=lambda bas, bit: tr.toy, yayim=folder_tr / "yayim", veri_kimligi="x",
                             pencereler=dict(zip(("kal", "manset"), WINDOWS.values())))
        b = runner.Runner(folder, workers=0, read=lambda start, end: toy, published=folder / "published", data_identity="x", windows=WINDOWS)
        for (_, block_tr), (_, block) in zip(tr.kosucu.BLOKLAR.items(), runner.BLOCKS.items(), strict=True):
            block_tr(a)
            block(b)
        m.setattr(tr.rapor.kosucu, "anahtarlar", lambda: a.anahtarlar)
        m.setattr(report.runner, "keys", lambda: b.keys)
        yield folder_tr, folder


def leaves(x, path=""):
    """(depth, value) of the leaves in document order; code and data digests left out."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k not in ("anahtar", "anahtarlar", "key", "keys", "satir_ozeti", "line_digest"):
                yield from leaves(v, path + "/")
    elif isinstance(x, list):
        yield path, len(x)
        for v in x:
            yield from leaves(v, path + "[")
    else:
        yield path, x if not isinstance(x, str) else str


@pytest.mark.parametrize("file_tr,file_", [("kosu.json", "run.json"), ("demo.json", "demo.json"), ("kalibrasyon.json", "calibration.json"),
                                           ("tam.json", "exact.json"), ("sonradan.json", "added_later.json"),
                                           ("ayristir.json", "decomposition.json"), ("birlesim.json", "combination.json")])
def test_the_run_gives_the_same_numbers(runs, file_tr, file_):
    a, b = (json.loads((folder / name).read_text(encoding="utf-8")) for folder, name in zip(runs, (file_tr, file_)))
    a, b = list(leaves(a)), list(leaves(b))
    assert len(a) == len(b) > 10
    assert [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y][:5] == []


# --- the reports ---

NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def line_numbers(line: str, turkish: bool) -> Counter:
    """The numbers of a report line as a multiset (the order of words differs between the languages)."""
    return Counter(x.translate(str.maketrans(".,", ",.")).replace(",", "") if turkish else x.replace(",", "") for x in NUMBER.findall(line))


def assert_same_report(tr_text: str, en_text: str) -> None:
    a, b = tr_text.splitlines(), en_text.splitlines()
    assert sum(x.startswith("=== ") for x in a) == sum(x.startswith("=== ") for x in b) == 27
    different = [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]
    assert different[:4] == []
    assert len(a) == len(b)


def printed(main, argv: list[str], capsys) -> str:
    code = main(argv)
    c = capsys.readouterr()
    assert code == 0, c.err
    return c.out


def test_the_reports_of_the_toy_run(tr, runs, capsys):
    folder_tr, folder = runs
    assert_same_report(printed(tr.rapor.main, ["--kosu", str(folder_tr / "kosu.json")], capsys),
                       printed(report.main, ["--run", str(folder / "run.json")], capsys))


# (arm, path, late column, late count) set in both years; the rest of the invented run follows from them
NONE_PASSES = [(name, 3, "store", 21) for name in ("K1", "K2", "K3", "K4", "K5")]
K2_HEADLINE = [(name, 0, "store", 99) for name in ("K1", "K3", "K4", "K5")] + [("K2", path, "online", 90) for path in s.PATHS]


def set_late(breakdown: dict, columns: dict, column: str, count: int) -> None:
    breakdown[columns[column]] = count
    if column == "online":  # the late distribution and the unavoidable late orders stay consistent
        gaps = breakdown[columns["gaps"]]
        gaps[:], breakdown[columns["unavoidable"]] = [0] * 3 + [count] + [0] * (len(gaps) - 4), 0


@pytest.mark.parametrize("change", [[], NONE_PASSES, K2_HEADLINE], ids=["as it is", "no arm passes", "K2 is the headline"])
def test_the_reports_of_the_invented_run(tr, tmp_path, capsys, monkeypatch, change):
    import fake_run
    a, b = tr.sahte_kosu.kosu(), fake_run.run()
    columns_tr = {"store": "kesimi_kacan_magaza", "online": "kesimi_kacan_online", "gaps": "gec_kalan_dk", "unavoidable": "yapisal_gec"}
    columns = {"store": "missed_cutoff_store", "online": "missed_cutoff_online", "gaps": "late_release_gap", "unavoidable": "unavoidable_late"}
    for name, path, column, count in change:
        for years, names in ((a["yillar"], columns_tr), (b["years"], columns)):
            for y in years.values():
                set_late(y[name][path], names, column, count)
    if change:
        a, b = tr.sahte_kosu.yeniden(a), fake_run.rebuild(b)
    (tmp_path / "tr").mkdir(), (tmp_path / "en").mkdir()
    assert_same_report(printed(tr.rapor.main, ["--kosu", str(tr.sahte_kosu.yaz(tmp_path / "tr", a))], capsys),
                       printed(report.main, ["--run", str(fake_run.write(tmp_path / "en", b))], capsys))


def test_the_demo_file_of_the_toy_run(runs):
    """`scenarios.build` on the English run gives the numbers of the Turkish `senaryolar.py` on the Turkish run."""
    import senaryolar

    import site_demo
    a, b = (json.loads((folder / "demo.json").read_text(encoding="utf-8")) for folder in runs)
    a, b = senaryolar.uret(a, "x"), scenarios.build(b, "x")
    assert site_demo.numbers(a["sonuclar"]) == site_demo.numbers(b["results"])
