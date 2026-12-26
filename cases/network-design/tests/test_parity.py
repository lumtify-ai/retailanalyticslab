"""This case against the Turkish one: the same numbers, exactly.

    ..\\..\\.venv\\Scripts\\python -m pytest -q -m parity

Four comparisons, none with a tolerance:

- the toy network: every table; then all five blocks of the runner, the story and the same-goods runs in both editions. The Turkish files, put in
  English by `turkish_run.translate`, must be the English files, names and numbers;
- the report on the toy run, line by line: the numbers of every line, in both number formats;
- the sales engine on the SMALL simulated world: a run with other days, one with an unannounced delay, and the same-goods replay;
- the Turkish full run (its git-ignored `cikti/`): the English report printed from it has the numbers of `rapor.txt`, line by line.
"""

import contextlib
import dataclasses
import io
import json
import re
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest

import day_line
import report
import toy
import turkish_run
from network_design import constants, engine, runner, same_goods, same_goods_runner, sales, sales_engine, story

pytestmark = pytest.mark.parity
FILES = {"kalibrasyon": "calibration", "pazartesi": "mondays", "kosu": "run", "hikaye": "story", "ayni_mal": "same_goods"}
KEYS = {"key", "keys", "run_key"}  # freshness keys: digests of each edition's own code
NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


def line_numbers(line: str, turkish: bool) -> Counter:
    return Counter((n.translate(str.maketrans(".,", ",.")) if turkish else n).replace(",", "") for n in NUMBER.findall(line))


def different_lines(tr: str, en: str) -> list[tuple[int, str, str]]:
    a, b = tr.splitlines(), en.splitlines()
    assert len(a) == len(b)
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b), 1) if line_numbers(x, True) != line_numbers(y, False)]


def printed(main, argv: list[str]) -> str:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    assert code == 0, err.getvalue()
    return out.getvalue()


@pytest.fixture(scope="module")
def turkish(turkish_case):
    import oyuncak
    from ag_opt import ayni_mal_kosucu, hikaye, kosucu, olcu, sabitler, tasima
    import test_rapor
    return SimpleNamespace(oyuncak=oyuncak, same=ayni_mal_kosucu, story=hikaye, runner=kosucu, measure=olcu, constants=sabitler,
                                                        transport=tasima, test_report=test_rapor)


@pytest.fixture(scope="module")
def both_runs(turkish, tmp_path_factory):
    """The whole run on the toy network in both editions: a few minutes."""
    folder, m = tmp_path_factory.mktemp("runs"), pytest.MonkeyPatch()
    m.setattr(turkish.constants, "YOLLAR", toy.PATHS)
    m.setattr(constants, "PATHS", toy.PATHS)
    data, data_tr = toy.report_data(toy.toy_data()), turkish.test_report._veri(turkish.oyuncak.oyuncak_veri())
    windows_tr = turkish.test_report.PENCERE
    z = turkish.measure.olc(turkish.measure.Kol("A0", ("GEBZE",), turkish.transport.lumoda), data_tr, 0, pd.date_range(*toy.WINDOWS["headline"])).ozet
    k = turkish.runner.Kosucu(folder / "tr", isci=0, oku=lambda: data_tr, satis_kos=turkish.test_report.uydurma_satis,
                              yayim=lambda p: {"kamyon": z["donem_kamyon_tl"], "parsiyel": z["donem_parsiyel_tl"]}, veri_kimligi="x", pencereler=windows_tr)
    r = toy.make_runner(data, folder / "en", toy.WINDOWS, published_=lambda p: {"truck": z["donem_kamyon_tl"], "part_load": z["donem_parsiyel_tl"]})
    for block in turkish.runner.BLOKLAR.values():
        block(k)
    for block in runner.BLOCKS.values():
        block(r)
    turkish.story.yaz(lambda: data_tr, windows_tr, k.dizin, "x")
    story.write(lambda: data, toy.WINDOWS, r.folder, "x")
    gap = -25.0 * sum(x for _, x in turkish.same.vektorler(k)["A0"].gun)
    m.setattr(turkish.test_report, "_A0_FARKI", gap)
    turkish.same.kos(k, turkish.same.Kapsam("manset", windows_tr["manset"], toy.PATHS, k.dizin), lambda x: None, turkish.test_report.uydurma_is, 0)
    same_goods_runner.run(r, same_goods_runner.Scope("headline", toy.WINDOWS["headline"], toy.PATHS, r.folder), lambda x: None, toy.made_up_job(gap), 0)
    yield k, r, data, data_tr
    m.undo()


def test_the_toy_tables_are_the_turkish_ones(turkish):
    tr = turkish.oyuncak.oyuncak_veri()
    for en, tr_ in ((toy.toy_data(), tr), (toy.report_data(toy.toy_data()), turkish.test_report._veri(tr))):
        assert len(en.tables) >= 10
        for name, table in en.tables.items():
            pd.testing.assert_frame_equal(engine.english_table(name, tr_.tablolar[engine._TABLES[name]])[list(table.columns)], table, check_dtype=False, obj=name)


def _comparable(x, digests: dict[str, str]):
    """Without the freshness keys; the digests of the sales runs, which are made of store ids, replaced by the run's place."""
    if isinstance(x, dict):
        return {digests.get(k.removeprefix("i"), k): _comparable(v, digests) for k, v in x.items() if k not in KEYS}
    if isinstance(x, list):
        return [_comparable(v, digests) for v in x]
    return digests.get(x.removeprefix("i"), x) if isinstance(x, str) else x


def _digests(run: dict) -> dict[str, str]:
    """Identity of a sales run → the first arm that has it."""
    out: dict[str, str] = {}
    for name, x in run["sales"].items():
        out.setdefault(x["identity"], f"run of {name}")
    return out


@pytest.mark.parametrize("tr_name", FILES)
def test_every_result_file_is_the_turkish_one(both_runs, tr_name):
    k, r, *_ = both_runs
    tr, en = (json.loads((folder / f"{name}.json").read_text(encoding="utf-8")) for folder, name in ((k.dizin, tr_name), (r.folder, FILES[tr_name])))
    runs = turkish_run.translate(json.loads((k.dizin / "kosu.json").read_text(encoding="utf-8"))), json.loads((r.folder / "run.json").read_text(encoding="utf-8"))
    tr, en = _comparable(turkish_run.translate(tr), _digests(runs[0])), _comparable(en, _digests(runs[1]))
    assert len(json.dumps(en)) > 1000 and tr == en


def test_the_report_is_the_turkish_one_line_by_line(both_runs, turkish, monkeypatch):
    import gun_cizgisi
    import rapor
    k, r, data, data_tr = both_runs
    run_tr, run_en = k.dizin / "kosu.json", r.folder / "run.json"
    stored = {f: json.loads(f.read_text(encoding="utf-8")) for f in (run_tr, run_en, r.folder / "story.json")}
    keys_tr, keys_en = stored[run_tr]["anahtarlar"], stored[run_en]["keys"]
    monkeypatch.setattr(turkish.runner, "anahtarlar", lambda kimlik=None: keys_tr)
    monkeypatch.setattr(runner, "keys", lambda data_key=None: keys_en)
    monkeypatch.setattr(gun_cizgisi, "oku", lambda a, b: turkish.test_report._pencerede(data_tr, a, b))
    d = data.tables["delivery"]
    monkeypatch.setattr(day_line, "read", lambda a, b: dataclasses.replace(data, tables=data.tables | {"delivery": d[d.date.between(a, b)]}))
    tr, en = printed(rapor.main, ["--kosu", str(run_tr)]), printed(report.main, ["--run", str(run_en)])
    assert len(en.splitlines()) > 700 and different_lines(tr, en) == []


# --- the sales engine on the SMALL world -----------------------------------------------

LAST, SLICES = "2023-04-30", [("2023-01-01", "2023-02-28"), ("2023-03-01", "2023-04-30")]


@pytest.fixture(scope="module")
def worlds(turkish_case):
    from perakende_veri.v4.dunya import dunya_kur
    from perakende_veri.v4.magaza import Olcek
    return dunya_kur(Olcek.KUCUK), sales_engine.world(sales_engine.SMALL)


@pytest.mark.parametrize("path, days, late", [(0, None, None), (1, {"M001": 1, "M004": 4, "M077": 3}, None), (2, {"M001": 2}, {"M021": 1, "M022": 1})])
def test_a_sales_run_is_the_turkish_one(worlds, path, days, late):
    from ag_opt import satis
    tr_world, world = worlds

    def en(x):
        return x and {turkish_run.value(m): g for m, g in x.items()}
    a = satis.kos(satis.senaryo("x", tr_world, days, late), tr_world, LAST, path)
    b = sales.run(sales.scenario("x", world, en(days), en(late)), world, LAST, path)
    a, b = ({k: v for k, v in x.items() if k not in ("imza", "signature")} for x in (a, b))
    assert sum(b["daily"]["units"]) > 1000 and turkish_run.translate(a) == b


def test_the_same_goods_replay_is_the_turkish_one(worlds, tmp_path):
    from ag_opt import ayni_mal
    from ag_opt.satis_isi import Vektor
    from network_design.sales_job import Vector
    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.dunya import yolda_gun
    tr_world, _ = worlds
    today = {m: int(g) for m, g in zip(tr_world.magazalar.magaza_id, yolda_gun(tr_world.depo_mesafe_km))}
    faster = today | {m: 1 for m in list(today)[:12]}
    for name, days in (("a0", today), ("fast", faster)):
        first = {} if name == "a0" else {"a0": tmp_path / "tr_a0.json"}
        ayni_mal.is_(Vektor.kur(days), LAST, 0, SLICES, tmp_path / f"tr_{name}.json", olcek=Olcek.KUCUK, **first)
        first = {} if name == "a0" else {"a0": tmp_path / "en_a0.json"}
        same_goods.job(Vector.build({turkish_run.value(m): g for m, g in days.items()}), LAST, 0, SLICES, tmp_path / f"en_{name}.json", scale=sales_engine.SMALL, **first)
        tr = turkish_run.record(json.loads((tmp_path / f"tr_{name}.json").read_text(encoding="utf-8")))
        en = json.loads((tmp_path / f"en_{name}.json").read_text(encoding="utf-8"))
        assert sum(en["daily"]["units"]) > 1000 and ("orders" in en) == (name == "a0")
        for x in en.get("orders", ()):
            assert x.pop("type") == "continuous"
        assert {k: v for k, v in tr.items() if k != "signature"} == {k: v for k, v in en.items() if k not in ("signature", "fingerprint")}, name


# --- the Turkish full run --------------------------------------------------------------


def test_the_full_run_gives_the_numbers_of_the_turkish_report(tmp_path):
    source = turkish_run.TR_CASE / "cikti"
    if not all((source / f).exists() for f in ("kosu.json", "hikaye.json", "ayni_mal.json", "rapor.txt")):
        pytest.skip(f"no Turkish run at {source}")
    en = printed(report.main, ["--run", str(turkish_run.convert(source, tmp_path))])
    assert different_lines((source / "rapor.txt").read_text(encoding="utf-8"), en) == []
    assert not re.search(r"[çğıöşüÇĞİÖŞÜ]", en) and len(en.splitlines()) > 800
