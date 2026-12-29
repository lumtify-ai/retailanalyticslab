"""Parity with the Turkish edition (`pytest -m parity`; needs the Turkish repository next to this one).

The English edition makes no full run of this case. These tests show that the ported code is the Turkish code:

- on the SMALL world (20 stores and the online channel, built by the generator with its own seeds; `small_world.py`) both editions run
  the whole case, each on its own tables and its own extract of the hidden world record: the Turkish one on the Turkish tables, this
  one on the relabelled tables. The world records, the reads of the published tables, the learnt share of the position, every run
  (sixteen arms, five click streams) and the whole analysis are the same, exactly, after the Turkish keys, arm names, list names,
  product names and option ids are put in English (`turkish_run.translate`); and so are the two reports, line by line by their
  numbers;
- the Turkish full run, read through `turkish_run.py`, prints the Turkish report's numbers line by line.

**One thread.** The Turkish case reads through DuckDB's default connection with all its threads; this case reads through one
connection with one thread (`data.connection`). So that "exact" is shown where the order of addition is fixed, the default connection
is set to one thread here too.

`LUMODA_PR_PARITY_WORK` keeps the SMALL world and both editions' runs in a folder of your own, so that a second session takes minutes.
"""

import contextlib
import io
import json
import math
import pickle
import re
import sys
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
NAMES = {kind: {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == kind} for kind in ("pr_column", "pr_field")}
#: The master data's columns as the Turkish read names them → the published column whose values they hold.
MASTER = {"ad": "ad", "renk": "renk", "cinsiyet": "cinsiyet", "ust": "ust_kategori", "alt": "alt_kategori", "line": "line", "sezon": "sezon_kodu",
          "kumas": "kumas", "kalip": "kalip", "desen": "desen", "detay": "detay", "renk_kodu": "renk_kodu", "segment": "fiyat_segmenti",
          "model": "model_kodu", "option_id": "option_id"}


def line_numbers(line: str, turkish: bool) -> Counter:
    return Counter((n.translate(str.maketrans(".,", ",.")) if turkish else n).replace(",", "") for n in NUMBER.findall(line))


def different_lines(tr: str, en: str) -> list[tuple[int, str, str]]:
    a, b = tr.splitlines(), en.splitlines()
    assert len(a) == len(b)
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]


class Captured(io.StringIO):
    """Takes what a script prints; the Turkish `main`s reconfigure their stdout first."""

    def reconfigure(self, **_):
        pass


def printed(f, *args) -> str:
    out = Captured()
    with contextlib.redirect_stdout(out):
        f(*args)
    return out.getvalue()


def english(values: pd.Series, table: str, column: str) -> list:
    known = {v: G.value(table, column, v) for v in values.unique()}
    return values.map(known).tolist()


def same(a, b, at: str = "") -> None:
    """Two records are the same: the same keys, the same arrays with the same types, the same values."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and list(a) == list(b), at
        for k in a:
            same(a[k], b[k], f"{at}/{k}")
    elif isinstance(a, (tuple, list)):
        assert type(a) is type(b) and len(a) == len(b), at
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{at}/{i}")
    elif isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), at
    else:
        assert type(a) is type(b) and a == b, at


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
def editions(small):
    """Both editions set on the SMALL world: the Turkish case by its environment (`conftest.small`), this one by its constants."""
    from urun_siralama import sabitler

    from product_ranking import constants, engine
    assert (sabitler.CIKTI, sabitler.CRM, sabitler.CEKIRDEK) == (small["tr_output"], small["tr"] / "crm", small["tr"] / "retail")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(constants, "OUTPUT", small["en_output"])
        m.setattr(constants, "CRM", small["en"] / "crm")
        m.setattr(constants, "CORE", small["en"] / "retail")
        m.delenv("LUMODA_PR_TRIAL", raising=False)
        m.setattr(sys, "argv", ["parity"])
        engine.load_world.cache_clear()
        duckdb.sql("SET threads=1")
        yield small
        engine.load_world.cache_clear()


@pytest.fixture(scope="module")
def prepared(editions):
    from urun_siralama import kosu

    from product_ranking import runs
    return kosu.hazirla(), runs.prepare()


@pytest.fixture(scope="module")
def played(editions):
    """Every run of both editions on the SMALL world (a run that is already in the kept folder is not made again)."""
    from urun_siralama import kosu

    from product_ranking import runs
    with contextlib.redirect_stdout(Captured()):
        kosu.main()
        runs.main()
    return kosu.KOSULAR, runs.folder()


def small_scene(tr: dict, en: dict) -> int:
    """The SMALL world has a shorter range and not the story's skirt. The scene of the parity run is the Collection product launched
    inside the measured two years that was clicked most in its category list in its first fortnight; returns its place in the world."""
    from product_ranking import analysis, data
    from product_ranking.constants import COLLECTION, END, START
    world, k = en["world"], data.list_record(START, END)
    k = k[k.listed & k.list_name.str.startswith("category:")]
    place = pd.Series(np.arange(world.options), index=world.option_id)
    launch = pd.Series(world.launch, index=world.option_id)
    early = k[(k.day >= k.option_id.map(launch)) & (k.day < k.option_id.map(launch) + 14)].groupby("option_id").clicks.sum()
    line = en["products"].set_index("option_id").line
    fits = [x for x in early.index if line[x] == COLLECTION and data.day(START) + 30 <= launch[x] <= data.day(END) - 60]
    assert len(fits) > 5 and analysis.SCENE not in set(world.option_id)
    i = int(place[early[fits].idxmax()])
    assert G.id("option_id", tr["dn"].option_id[i]) == world.option_id[i]
    return i


@pytest.fixture(scope="module")
def analysed(played, prepared, editions):
    from urun_siralama import analiz

    from product_ranking import analysis
    tr, en = prepared
    i = small_scene(tr, en)
    with pytest.MonkeyPatch.context() as m, contextlib.redirect_stdout(Captured()):
        m.setattr(analiz, "SAHNE", str(tr["dn"].option_id[i]))
        m.setattr(analysis, "SCENE", str(en["world"].option_id[i]))
        analiz.main()
        analysis.main()
    return editions["tr_output"], editions["en_output"]


def test_the_world_record_is_the_turkish_one_under_this_cases_names(editions):
    from product_ranking import engine, world_build
    with open(editions["tr_output"] / "dunya.pkl", "rb") as f:
        tr = pickle.load(f)
    with open(editions["en_output"] / "world.pkl", "rb") as f:
        en = pickle.load(f)
    same(world_build.english(tr), en)
    assert set(en) == set(world_build.KEYS) | {"lists"} and set(en["prepared"]) == set(engine.PREPARED)
    assert en["prepared"]["list_names"] == tr["hz"]["listeler"] and len(en["lists"]) == len(tr["hz"]["listeler"]) > 20
    assert [G.id("option_id", x) for x in tr["option_id"]] == list(en["option_id"]) != list(tr["option_id"])
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]|kategori|arama", " ".join(en["lists"]))
    assert tr["sabit"] == en["click_constant"] > 0 and en["prepared"]["sales"].sum() > 10_000


def test_the_reads_of_the_published_tables_are_the_same(prepared):
    tr, en = prepared
    assert list(tr) == ["dn", "u", "dolu", "kayit", "egri", "denetim"] and list(en) == ["world", "products", "in_stock", "record", "curve", "check"]
    u, p = tr["u"], en["products"]
    assert [NAMES["pr_column"][c] for c in u.columns] == list(p.columns) and len(u) == len(p) > 300
    for column in u.columns:
        if column in MASTER:
            assert english(u[column], "urun", MASTER[column]) == p[NAMES["pr_column"][column]].tolist(), column
        else:
            assert u[column].dtype == p[NAMES["pr_column"][column]].dtype and np.array_equal(u[column].to_numpy(), p[NAMES["pr_column"][column]].to_numpy()), column
    k, r = tr["kayit"], en["record"]
    assert [NAMES["pr_column"][c] for c in k.columns] == list(r.columns) and len(k) == len(r) > 30_000
    assert english(k.liste, "online_liste_gunluk", "liste") == r.list_name.tolist()
    assert english(k.option_id, "online_liste_gunluk", "option_id") == r.option_id.tolist()
    for column in ("gun", "sira", "gosterim", "tiklama", "satin_alma", "listede"):
        assert np.array_equal(k[column].to_numpy(), r[NAMES["pr_column"][column]].to_numpy()), column
    assert (~r.listed).sum() > 0 and np.array_equal(tr["dolu"], en["in_stock"]) and 0 < en["in_stock"].mean() < 1
    assert tr["denetim"] == {"satir": en["check"]["rows"], "fark": en["check"]["difference"]} and en["check"]["rows"] > 30_000


def test_the_learnt_share_of_the_position_is_the_same(prepared):
    from urun_siralama import sira

    from product_ranking import position
    tr, en = prepared
    assert np.array_equal(tr["egri"], en["curve"]) and en["curve"][0] == 1 and en["curve"][9] < 0.5
    assert np.array_equal(sira.ham_egri(tr["kayit"]), position.raw_curve(en["record"]), equal_nan=True)
    assert sira.UZUN == position.LENGTH


def test_both_editions_play_the_same_arms_by_the_same_rules():
    from urun_siralama import analiz, sabitler
    from urun_siralama import yontemler as y

    from product_ranking import analysis, constants, methods
    key = turkish_run.key
    assert [key(k) for k in sabitler.KOLLAR] == constants.ARMS and (key(sabitler.TABAN), key(sabitler.MANSET)) == (constants.BASELINE, constants.HEADLINE)
    assert (sabitler.GUN0, sabitler.GECMIS_BAS, sabitler.BAS, sabitler.SON, sabitler.AKISLAR) == (
        constants.DAY0, constants.HISTORY_START, constants.START, constants.END, constants.STREAMS)
    assert [(key(a), key(b)) for a, b in analiz.CIFT] == analysis.PAIRS and analiz.YARIYIL == analysis.HALF_YEARS and analiz.YAS == analysis.AGES
    assert (analiz.YENI_GUN, analiz.YER) == (analysis.NEW_PERIOD, analysis.TOP) and [key(k) for k in analiz.SAHNE_KOL] == analysis.SCENE_ARMS
    assert G.id("option_id", analiz.SAHNE) == analysis.SCENE
    assert (y.PENCERE, y.YENI, y.YERLER) == (methods.WINDOW, methods.NEW_DAYS, methods.PLACES)
    assert [NAMES["pr_column"][c] for c in y.OZELLIKLER] == methods.FEATURES


def test_every_run_is_the_same(played):
    from urun_siralama import sabitler

    from product_ranking import constants, runs
    tr_runs, en_runs = played
    fields = dict(zip(("beklenen", "bedenli", "agirlik", "tik_option", "gerceklesen", "satis_sira"), runs.KEPT)) | {"sira": "positions"}
    assert [NAMES["pr_field"][k] for k in fields] == list(fields.values())
    kept = {}
    for arm_tr, arm_en in zip(sabitler.KOLLAR, constants.ARMS, strict=True):
        for stream in range(constants.STREAMS):
            with np.load(tr_runs / f"{arm_tr}_{stream}.npz") as a, np.load(en_runs / f"{arm_en}_{stream}.npz") as b:
                assert [fields[k] for k in a.files] == b.files and ("positions" in b.files) == (stream == 0), (arm_en, stream)
                for k in a.files:
                    assert a[k].dtype == b[fields[k]].dtype and np.array_equal(a[k], b[fields[k]]), (arm_en, stream, k)
                kept[arm_en, stream] = (float((b["expected"] * b["weight"]).sum()), float(b["realised"].sum()))
    # the runs are not empty and not all alike: a method moves the clicks, a stream moves the chance and not the expected clicks of Lumoda
    assert kept["lumoda", 0][0] > 0 and kept["corrected", 0][0] > 1.05 * kept["lumoda", 0][0] > 1.05 * kept["random", 0][0]
    assert kept["lumoda", 0][0] == kept["lumoda", 1][0] and kept["lumoda", 0][1] != kept["lumoda", 1][1]
    assert len({v[0] for v in kept.values()}) > 40


def test_the_whole_analysis_is_the_turkish_one(analysed):
    tr_out, en_out = analysed
    tr = turkish_run.translate(json.loads((tr_out / "analiz.json").read_text(encoding="utf-8")))
    en = json.loads((en_out / "analysis.json").read_text(encoding="utf-8"))
    # DuckDB hands the four kinds of list back in no order; the report sorts them by their share
    assert set(tr["list_kinds"]["share"]) == set(en["list_kinds"]["share"])
    tr["list_kinds"]["share"] = {k: tr["list_kinds"]["share"][k] for k in en["list_kinds"]["share"]}
    assert differences(tr, en) == []
    assert list(en) == ["check", "curve", "arm", "pairs", "verdict", "traffic", "experiment", "clicks_and_sales", "scene", "two_lists", "list_kinds",
                        "top_click_share"]
    assert len(en["arm"]) == 16 and len(en["pairs"]) == 19 and en["arm"]["corrected"]["difference"]["n"] == 5
    assert en["arm"]["corrected"]["difference"]["median"] > 5 and en["experiment"]["revenue_factor"] > 1 and len(en["scene"]["by_day"]) == 28


def stopped(f, *args) -> tuple[str, str]:
    """What a report printed before it stopped, and the error it stopped on (none if it printed to the end)."""
    out = Captured()
    try:
        with contextlib.redirect_stdout(out):
            f(*args)
    except (ZeroDivisionError, IndexError) as e:
        return out.getvalue(), type(e).__name__
    return out.getvalue(), ""


def test_the_two_reports_of_the_small_run_say_the_same_as_far_as_they_go(analysed):
    """The lists of the SMALL world are 15 positions long, and the report asks for the share of positions 33 and 48 (and later for
    the first twenty of a list): the Turkish report stops there, dividing by zero, and so does this one. What both print before that
    has the same numbers line by line, and the cells of the demo, which need no such position, are the same. The report as a whole
    is compared on the full run (the next test)."""
    import rapor
    tr_out, en_out = analysed
    assert rapor.CIKTI == tr_out
    (tr, tr_error), (en, en_error) = stopped(rapor.main), stopped(report.report, report.read(en_out))
    assert tr_error == en_error == "ZeroDivisionError"
    assert different_lines(tr, en) == [] and len(en.splitlines()) == 24 and "0.000" in en.splitlines()[-2]
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en)
    cells = report.demo(report.read(en_out))
    turkish = rapor.demo(json.loads((tr_out / "analiz.json").read_text(encoding="utf-8")))
    assert [{turkish_run.key(k): (turkish_run.key(v) if isinstance(v, str) else v) for k, v in r.items()} for r in turkish] == cells
    assert len(cells) == 12 and {r["list"] for r in cells} == {"Women's Bottoms", "Women's Tops"}
    assert [type(v) for v in cells[0].values()] == [str, str, float, int, int, float]


def test_the_full_run_gives_the_numbers_of_the_turkish_report(tmp_path):
    source = turkish_run.TR_CASE / "cikti"
    if not all((source / f).exists() for f in ("analiz.json", "rapor.txt")):
        pytest.skip(f"no Turkish run at {source}")
    en = printed(report.report, report.read(turkish_run.convert(source, tmp_path)))
    assert different_lines((source / "rapor.txt").read_text(encoding="utf-8"), en) == []
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en) and len(en.splitlines()) == 305
