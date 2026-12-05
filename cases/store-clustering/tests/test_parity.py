"""Parity with the Turkish run: every number of the English run equals the Turkish one.

The Turkish run is the Turkish edition's outputs (`vakalar/kumeleme/cikti/`: `rapor.txt` — the source of every
number in the six Turkish articles and the demo dial — `sonuc.json`, `hikaye.json`; `kumeler.json` in git; the
Turkish site's `src/data/senaryolar/magaza-gruplama.json`); the English run is this case's `output/`
(`report.txt`, `result.json`, `story.json`), `clusters.json` and the English site's
`src/data/scenarios/store-grouping.json`. The tests skip without the outputs, naming the missing file.

    pytest -m parity          # LUMODA_TR_SC_CASE defaults to the Turkish checkout's vakalar/kumeleme

Comparisons (exact; no tolerance anywhere):

  report    line by line (`parity.lines.compare`): the same number of lines, and on every line the same
            numbers in the same order (Turkish 1.234,5 / %12,3 / −%3,2 → the value with its printed decimals;
            English 1,234.5 / 12.3% / −3.2%) and the same store ids (Turkish ids through the glossary).
  JSON      every JSON output against its Turkish twin translated through the glossary
            (`parity.translate.translate`): the same keys in the same order, every number equal, every label
            the English of the Turkish label. Digests of names (partition and feature identities, the code
            digest, the data fingerprint) are dropped on both sides (`translate.comparable`).

Without a full run (on this machine the Turkish outputs do not exist yet either), two smaller parities run:

  fake report   the English report of `tests/fake_result.py` against the Turkish report of the Turkish
                `tests/sahte_sonuc.py` (the same numbers): `tests/parity/tr_fake_report.py` writes the Turkish
                side (seconds).
  SMALL world   every block of the run (scope, rules, the raw feature tables S1/S2/S4/S5, the recommendation's
                candidate table, referee, stability, new store, ablation, story, demo) on the generator's SMALL
                world, Turkish case on the Turkish tables, English case on the relabelled ones
                (`small_world.py`, `small_tr.py`, `small_en.py`; ~5 min).
"""

import json
import os
from pathlib import Path

import pytest

from parity import lines
from parity import translate as T

pytestmark = pytest.mark.parity

HERE = Path(__file__).resolve().parent
CASE = HERE.parent
OUTPUT = CASE / "output"
PARITY = OUTPUT / "parity"
SITE = CASE.parents[1] / "site"
TR_CASE = Path(os.environ.get("LUMODA_TR_SC_CASE", r"C:\Claude\perakendeanalitigi\vakalar\kumeleme"))
TR_OUTPUT = Path(os.environ.get("LUMODA_TR_SC_OUTPUT", TR_CASE / "cikti"))
TR_SITE = Path(os.environ.get("LUMODA_TR_SITE", TR_CASE.parents[1] / "site"))


def _need(*paths: Path) -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        pytest.skip(f"missing: {missing}")


def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _equal_through_glossary(tr, en, *, drop=()) -> None:
    a = T.comparable(T.translate(tr))
    b = T.comparable(en)
    for k in drop:
        a.pop(k, None)
        b.pop(k, None)
    problems = T.differences(a, b)
    assert not problems, "\n".join(problems)


# ---------------------------------------------------------------- the full run


def test_report_equals_the_turkish_line_by_line():
    tr, en = TR_OUTPUT / "rapor.txt", OUTPUT / "report.txt"
    _need(tr, en)
    problems = lines.compare(tr.read_text(encoding="utf-8"), en.read_text(encoding="utf-8"))
    assert not problems, "\n".join(problems[:20])


def test_result_equals_the_turkish():
    tr, en = TR_OUTPUT / "sonuc.json", OUTPUT / "result.json"
    _need(tr, en)
    _equal_through_glossary(_json(tr), _json(en))


def test_story_equals_the_turkish():
    tr, en = TR_OUTPUT / "hikaye.json", OUTPUT / "story.json"
    _need(tr, en)
    _equal_through_glossary(_json(tr), _json(en))


def test_clusters_json_equals_the_turkish():
    """`clusters.json` (Initial Allocation path 0 reads it) against the Turkish `kumeler.json`. Until the English
    run rewrites it, `clusters.json` is the relabelled Turkish file (`parity/seed_clusters.py`) and the test
    checks the seed is the translation; after the run, that the English run's mappings are the Turkish run's."""
    tr, en = TR_CASE / "kumeler.json", CASE / "clusters.json"
    _need(tr, en)
    _equal_through_glossary(_json(tr), _json(en))


def test_demo_file_equals_the_turkish():
    tr, en = TR_SITE / "src" / "data" / "senaryolar" / "magaza-gruplama.json", \
        SITE / "src" / "data" / "scenarios" / "store-grouping.json"
    _need(tr, en)
    a, b = _json(tr), _json(en)
    # the parameters' labels are prose; the values, the summaries and the rows' sizes are compared
    assert [p["degerler"] for p in a["parametreler"]] == [p["values"] for p in b["parameters"]]
    assert list(a["sonuclar"]) == list(b["results"])
    for k, r in a["sonuclar"].items():
        e = b["results"][k]
        assert list(r["ozet"].values()) == list(e["summary"].values()), k
        assert [(x["kume"], x["magaza"]) for x in r["satirlar"]] == [(x["cluster"], x["stores"]) for x in e["rows"]], k


# ---------------------------------------------------------------- the smaller parities


def test_fake_report_equals_the_turkish_line_by_line():
    """The English report of the fake result equals the Turkish report of the Turkish fake result (the same
    numbers): the same lines, and on every line the same numbers and store ids in the same order."""
    tr = PARITY / "tr_fake_report.txt"
    _need(tr)
    import report
    from tests import fake_result

    import scenarios
    from store_clustering import game

    s = fake_result.result()
    demo = scenarios.build(s)
    v = report.Data(result=s, clusters=game.clusters_record(s), demo_file=demo,
                    demo_bytes=len((scenarios.text(demo) + "\n").encode("utf-8")))
    code, en = report.buffered(lambda: report.body(v))
    assert code == 0
    problems = lines.compare(tr.read_text(encoding="utf-8"), en)
    assert not problems, "\n".join(problems[:20])


def test_small_world_equals_the_turkish():
    """Every block of the run on the SMALL world: the Turkish case on the Turkish tables, the English case on
    the relabelled ones; equal through the glossary, exactly (the raw feature tables cell by cell, every ARI,
    silhouette, stability, share and label)."""
    tr, en = PARITY / "small_tr.json", PARITY / "small_en.json"
    _need(tr, en)
    a, b = _json(tr), _json(en)
    assert not any("error" in v for v in b.values() if isinstance(v, dict) and len(v) == 1), \
        {k: v for k, v in b.items() if isinstance(v, dict) and len(v) == 1}
    _equal_through_glossary(a, b)
