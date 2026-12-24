"""The ported code equals the Turkish code on the toy warehouse: same numbers, exactly, after translating names.

    ..\\..\\.venv\\Scripts\\python -m pytest -q -m parity

    toy world      the English toy tables are the Turkish toy tables, translated through the glossary
    slottings      every arm with every setting the run builds, on both windows and for both picking methods, gives the same table row by row
    the measures   the search estimate, the expected lines and the picking methods' tours
    the run        every block of the runner on toy windows: every JSON file has the same shape and the same numbers (digests of code and data differ and are
                   left out)
    report         both reports printed from that run, and from the run with its late counts changed, line by line: the same sections, the same number of
                   lines, the same numbers on every line
    demo           the demo file built from the run

Both cases run in this process against the same pinned generator. The Turkish case is `LUMODA_TR_WS_CASE` (default
../perakendeanalitigi/vakalar/depo-yerlesimi next to this repo); without it the tests skip.
"""

import copy
import dataclasses
import json
import re
import statistics
import types
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import report
import scenarios
import site_demo
import toy
from warehouse_picking import engine
from warehouse_slotting import constants as s
from warehouse_slotting import expected, history, measure, moving, runner, search

pytestmark = pytest.mark.parity

GRIDS_TR = {"ALPHA_GRID": "ALFA_IZGARA", "P_GRID": "P_IZGARA", "H_GRID": "H_IZGARA"}
# the codes of the arms and methods are lower case in the glossary (s0, o)
CODE = {r["name_tr"]: r["name_en"][0].upper() + r["name_en"][1:] if re.match(r"Y\d|[TD]$", r["name_tr"]) else r["name_en"]
        for r in engine._G.rows("library.tsv") if r["kind"] == "ws_value"}


@pytest.fixture(scope="module")
def tr(turkish_case):
    """The Turkish modules under one name; `toy` is its long toy warehouse."""
    import rapor
    import sahte_kosu
    import senaryolar
    from yerlesim_opt import arama, beklenen, gecmis, kosucu, olcu, sabitler, tasima
    return types.SimpleNamespace(toy=sahte_kosu.uzun_veri.__wrapped__(), arama=arama, beklenen=beklenen, gecmis=gecmis, kosucu=kosucu, olcu=olcu,
                                 sabitler=sabitler, tasima=tasima, rapor=rapor, sahte_kosu=sahte_kosu, senaryolar=senaryolar)


def _night_id(value: str) -> str | None:
    """The toy's hand-written orders have ids of their own form in the Turkish toy."""
    return {"O-G": toy.night_order, "O-H": toy.night_order_with_last}[value[:3]](value[3:]) if value[:3] in ("O-G", "O-H") else None


@pytest.fixture(scope="module")
def in_english():
    """`f(df, table)`: a Turkish frame in English, whatever its table."""
    published, domains = engine._english_value, {(r["table_tr"], r["column_tr"]): r["domain"] for r in engine._G.rows("value_columns.tsv") if r["form"] in ("id", "value")}

    def f(df: pd.DataFrame, table: str) -> pd.DataFrame:
        names = {c: e for (t, c), e in engine._G.columns.items() if t == table}
        x = {c: engine._translate(df[c], lambda v, kind: _night_id(v) or published(v, kind), domains[table, c]) for c in df if (table, c) in domains}
        return df.assign(**x).rename(columns=lambda c: names[c])
    return f


TABLES = {"pick_order": "toplama_emri", "pick_line": "toplama_satiri", "dc_location": "depo_lokasyon", "slotting": "yerlesim", "product_dimensions": "urun_fizik",
          "product": "urun", "shift": "vardiya", "picker": "toplayici", search.TABLE: "toplama_gerceklesen"}


def test_the_toy_worlds_are_the_same(tr, long_toy, in_english):
    assert long_toy.seed == tr.toy.tohum
    assert set(TABLES) == set(long_toy.tables) and set(TABLES.values()) == set(tr.toy.tablolar)
    for name, twin in TABLES.items():
        a, b = in_english(tr.toy.tablolar[twin], twin), long_toy.tables[name]
        pd.testing.assert_frame_equal(a[b.columns], b, check_exact=True)
        assert set(a.columns) == set(b.columns)


# --- the run ---


@pytest.fixture(scope="module")
def runs(tr, long_toy, tmp_path_factory):
    """Every block of both runners on the short windows → (Turkish runner, English runner); the keys are pinned to the toy data."""
    folder_tr, folder = tmp_path_factory.mktemp("tr"), tmp_path_factory.mktemp("en")
    with pytest.MonkeyPatch.context() as m:
        for name, grid in toy.GRIDS.items():
            m.setattr(s, name, grid)
            m.setattr(tr.sabitler, GRIDS_TR[name], grid)
        a, b = tr.sahte_kosu.kur(tr.toy, folder_tr), toy.make_runner(long_toy, folder)
        for (_, block_tr), (_, block) in zip(tr.kosucu.BLOKLAR.items(), runner.BLOCKS.items(), strict=True):
            block_tr(a)
            block(b)
        keys_tr, keys = tr.kosucu.anahtarlar, runner.keys
        m.setattr(tr.kosucu, "anahtarlar", lambda identity=None: keys_tr("x"))
        m.setattr(runner, "keys", lambda identity=None: keys("x"))
        yield a, b


def _twin(name: str) -> str:
    """The English file name of a Turkish slotting: `Y5_a0.1-p1-h14_T` → `S5_a0.1-p1-h14_O`."""
    arm, setting, method = re.fullmatch(r"(.+?)_(a[^_]+)(?:_(\w))?", name).groups()
    return "_".join(x for x in (CODE[arm], setting, method and CODE[method]) if x)


def test_every_slotting_of_the_run_is_the_same(runs, in_english):
    a, b = (runs[0].dizin / "yerlesim" / runs[0].anahtarlar["yerlesim"], runs[1].folder / "slotting" / runs[1].keys["slotting"])
    arms = set()
    for window_tr, window in (("kal", "cal"), ("manset", "headline")):
        files = {_twin(p.stem): p for p in (a / window_tr).glob("*.parquet")}
        twins = {p.stem: p for p in (b / window).glob("*.parquet")}
        assert files.keys() == twins.keys()
        for name, p in files.items():
            d_tr, d = pd.read_parquet(p), pd.read_parquet(twins[name])
            pd.testing.assert_frame_equal(in_english(d_tr, "yerlesim"), d, check_exact=True)
            arms.add((window, name.rpartition("_a")[0]))
    # calibration: S0, S2 on every alpha, S4 on every p and h, then S1, S3, S5; the headline: the ladder and the comparison arms
    assert {arm for window, arm in arms if window == "cal"} == {*s.ARM_ORDER, runner.UNLIMITED}
    assert {arm for window, arm in arms if window == "headline"} == {*s.ARM_ORDER, *s.COMPARISON}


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


@pytest.mark.parametrize("file_tr,file_", [("arama.json", "search.json"), ("kalibrasyon.json", "calibration.json"), ("kosu.json", "run.json"), ("demo.json", "demo.json")])
def test_the_run_gives_the_same_numbers(runs, file_tr, file_):
    a, b = (list(leaves(json.loads((folder / name).read_text(encoding="utf-8")))) for folder, name in zip((runs[0].dizin, runs[1].folder), (file_tr, file_)))
    assert len(a) == len(b) > 10
    assert [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y][:5] == []


def test_the_expected_lines_and_the_tours_are_the_same(tr, long_toy):
    """Beyond what the run asks for: several decision days (a new period, a launch, an ordinary Monday), every W, and both methods' tours."""
    d_tr, d = tr.gecmis.gunluk_satir(tr.toy), history.daily_lines(long_toy)
    np.testing.assert_array_equal(d_tr.satir, d.lines)
    np.testing.assert_array_equal(d_tr.hacim, d.volume)
    p_tr, p = tr.gecmis.urunler(tr.toy), history.products(long_toy)
    code = dict(zip(d.product, d_tr.urun, strict=True))
    for day, last in (("2023-08-14", "2023-08-20"), ("2023-08-21", "2023-10-08"), ("2023-09-11", "2023-09-24")):
        for w in expected.W_GRID:
            x = expected.expected(d, p, d.product, day, last, w)
            y = tr.beklenen.beklenen(d_tr, p_tr, [code[u] for u in d.product], day, last, w)
            assert x.tolist() == y.tolist()
    window = ("2023-08-07", "2023-09-15")
    for method_tr, method in zip(tr.sabitler.YONTEMLER, s.METHODS, strict=True):
        a, b = tr.gecmis.turlar(method_tr, window, tr.toy), history.tours(method, window, long_toy)
        for x, y in zip(dataclasses.astuple(a), dataclasses.astuple(b), strict=True):
            np.testing.assert_array_equal(x, y)


# --- the reports ---

NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def line_numbers(line: str, turkish: bool) -> Counter:
    """The numbers of a report line as a multiset (the order of words differs between the languages)."""
    return Counter(x.translate(str.maketrans(".,", ",.")).replace(",", "") if turkish else x.replace(",", "") for x in NUMBER.findall(line))


def assert_same_report(tr_text: str, en_text: str) -> None:
    a, b = tr_text.splitlines(), en_text.splitlines()
    assert sum(x.startswith("=== ") for x in a) == sum(x.startswith("=== ") for x in b) == 22
    different = [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]
    assert different[:4] == []
    assert len(a) == len(b)


def printed(main, argv: list[str], capsys) -> str:
    code = main(argv)
    c = capsys.readouterr()
    assert code == 0, c.err
    return c.out


FIELDS_TR = {"arms": "kollar", "breakdown": "kirilim", "years": "yillar", "headline": "manset", "arm": "kol", "passing": "gecen", "S0": "Y0", "O": "T", "F": "D",
             "missed_cutoff_store": "kesimi_kacan_magaza", "missed_cutoff_online": "kesimi_kacan_online", "picker_hours": "toplayici_saat"}


def change(k: dict, late: dict, f, headline_arm, measured) -> None:
    """The late counts of (method, arm) become Lumoda's plus `late`; the fields that follow from them are built again. `f` gives a field's name."""
    for y in s.METHODS:
        arms = k[f("arms")][f(y)]
        base = arms[f("S0")][f("breakdown")]
        for name, x in arms.items():
            if (extra := late.get((y, s.ARM_ORDER.index(f"S{name[1]}") if name[1:].isdigit() else name))) is not None:
                for path, r in x[f("breakdown")].items():
                    for field, more in zip(("missed_cutoff_store", "missed_cutoff_online"), extra):
                        r[f(field)] = base[path][f(field)] + more
            for year in x[f("years")].values():  # the toy window is in a single year
                year[f("breakdown")] = x[f("breakdown")]
        arm, passing = headline_arm({name: measured(x) for name, x in arms.items()})
        k[f("headline")][f(y)] |= {f("arm"): arm, f("passing"): passing}


NONE_PASSES = {("O", i): (1, 0) for i in range(1, 6)} | {("F", i): (0, 2) for i in range(1, 6)}
ONLY_S5 = {("O", i): (3, 0) for i in range(1, 5)} | {("O", 5): (0, 0), ("F", 1): (0, 0)} | {("F", i): (0, 1) for i in range(2, 6)}
ALL_PASS = {(y, i): (0, 0) for y in s.METHODS for i in range(1, 6)}


@pytest.mark.parametrize("late", [None, NONE_PASSES, ONLY_S5, ALL_PASS], ids=["as it is", "no arm passes", "S5 and S1", "all pass"])
def test_the_reports(tr, runs, tmp_path, capsys, monkeypatch, late):
    files = {}
    for x, folder, run in ((runs[0], tmp_path / "tr", "kosu.json"), (runs[1], tmp_path / "en", "run.json")):
        folder.mkdir()
        source = getattr(x, "folder", None) or x.dizin
        k = json.loads((source / run).read_text(encoding="utf-8"))
        if late is not None:
            if run == "kosu.json":
                change(k, late, lambda a: FIELDS_TR.get(a, a), tr.olcu.manset_kolu, lambda a: tr.rapor.Olcum(a).sonuc)
            else:
                change(k, late, lambda a: a, measure.headline_arm, lambda a: report.Measured(a).result)
        files[run] = folder / run
        files[run].write_text(json.dumps(k), encoding="utf-8")
        (folder / "demo.json").write_text((source / "demo.json").read_text(encoding="utf-8"), encoding="utf-8")
        a, b, c, d = ("kollar", "Y0", "kirilim", "toplayici_saat") if run == "kosu.json" else ("arms", "S0", "breakdown", "picker_hours")
        hours = {y: round(statistics.median(r[d] for r in z[b][c].values())) for y, z in k[a].items()}
        monkeypatch.setattr(*((tr.sabitler, "YAYIMLANAN_SAAT") if run == "kosu.json" else (s, "PUBLISHED_HOURS")), hours)
    assert_same_report(printed(tr.rapor.main, ["--kosu", str(files["kosu.json"])], capsys), printed(report.main, ["--run", str(files["run.json"])], capsys))


# --- the demo ---


def test_the_demo_file_of_the_toy_run(tr, runs):
    """`scenarios.build` on the English run gives the content of the Turkish `senaryolar.py` on the Turkish run, translated by `site_demo.py`.

    The toy hour has no tour with a full cart, and the chosen W is longer than the texts have a word for: both sides take the tours of the other method, and
    two weeks."""
    a = json.loads((runs[0].dizin / "demo.json").read_text(encoding="utf-8"))
    b = json.loads((runs[1].folder / "demo.json").read_text(encoding="utf-8"))
    for x, one, full, tours in ((a["kollar"], "T", "D", "turlar"), (b["arms"], "O", "F", "tours")):
        for arm, other in zip(x[full].values(), x[one].values(), strict=True):
            arm[tours] = other[tours]
    a["hafta"] = b["weeks"] = 2
    for held in (True, False):
        for x, field in ((a["kollar"], "gecti"), (b["arms"], "passed")):
            for arms in x.values():
                for arm in arms.values():
                    arm[field] = held
        turkish = tr.senaryolar.uret(copy.deepcopy(a), "x")
        assert site_demo.translate(turkish) | {"version": "x"} == scenarios.build(b, "x")
        assert site_demo.numbers(turkish["sonuclar"]) == site_demo.numbers(scenarios.build(b, "x")["results"])


def test_the_moving_hours_are_the_same(tr, runs):
    """The nights of a run priced at every value of the grid."""
    x, y = (json.loads((r / name).read_text(encoding="utf-8")) for r, name in ((runs[0].dizin, "kosu.json"), (runs[1].folder, "run.json")))
    for a, b in zip((z for m in x["kollar"].values() for z in m.values()), (z for m in y["arms"].values() for z in m.values()), strict=True):
        for minutes in s.MOVE_GRID:
            assert tr.tasima.saat(tr.olcu.gece_tablosu(a["geceler"]), minutes) == moving.hours(measure.night_table(b["nights"]), minutes)
