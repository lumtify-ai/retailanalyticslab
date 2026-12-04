"""The site's demo JSONs are the Turkish run's, translated (rule B; `site_demos.py`).

    every number   the English file's numeric leaves, in document order, equal the Turkish
                   file's: same values, same types (an int stays an int), same count
    names          the shared demo comparison (`parity/compare.py`): parameter names and
                   values, result keys in order, measure names, status, gap, measured point
    labels         the English code's own labels (`scenarios.PARAMETERS`, `profit.parameters`)
    fresh          the files on disk are exactly what `site_demos.py` writes now

Skips when the Turkish site's scenario files or the English ones are missing
(`LUMODA_TR_SCENARIOS` overrides the Turkish directory).
"""

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "parity"))
import compare  # noqa: E402

import site_demos  # noqa: E402

PAIRS = [(tr, target) for tr, (target, _) in site_demos.FILES.items()]


def _numbers(x) -> list:
    """The numeric leaves of a JSON value in document order (booleans are not numbers)."""
    if isinstance(x, dict):
        return [n for v in x.values() for n in _numbers(v)]
    if isinstance(x, list):
        return [n for v in x for n in _numbers(v)]
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [x]
    return []


def _load(tr_name: str, target: Path) -> tuple[dict, dict]:
    tr_path = site_demos.TR_SCENARIOS / tr_name
    missing = [str(p) for p in (tr_path, target) if not p.exists()]
    if missing:
        pytest.skip("missing: " + ", ".join(missing) + " (run site_demos.py)")
    return (json.loads(tr_path.read_text(encoding="utf-8")),
            json.loads(target.read_text(encoding="utf-8")))


@pytest.mark.parametrize("tr_name,target", PAIRS, ids=[t for t, _ in PAIRS])
def test_every_number_equals_the_turkish_file(tr_name, target):
    tr, en = _load(tr_name, target)
    a, b = _numbers(tr), _numbers(en)
    assert len(a) == len(b) > 0
    assert [(type(x), x) for x in a] == [(type(x), x) for x in b]


@pytest.mark.parametrize("tr_name,target", PAIRS, ids=[t for t, _ in PAIRS])
def test_names_through_the_glossary(tr_name, target):
    tr, en = _load(tr_name, target)
    problems, compared = compare.demo_problems(tr, en)
    assert not problems, "\n".join(problems[:20])
    assert compared > 0


@pytest.mark.parametrize("tr_name,target", PAIRS, ids=[t for t, _ in PAIRS])
def test_labels_are_the_english_codes(tr_name, target):
    _, en = _load(tr_name, target)
    definitions = {d["name"]: d for d in site_demos.FILES[tr_name][1]}
    for q in en["parameters"]:
        d = definitions[q["name"]]
        assert q["label"] == d["label"]
        assert q.get("value_labels", {}) == {k: v for k, v in d.get("value_labels", {}).items()
                                             if k in q.get("value_labels", {})}
        assert set(q.get("value_labels", {})) == set(d.get("value_labels", {}))


def test_the_files_are_what_site_demos_writes():
    for tr_name, target in PAIRS:
        _load(tr_name, target)
    for target, content in site_demos.build().items():
        assert target.read_text(encoding="utf-8") == json.dumps(content, ensure_ascii=False, indent=1), \
            f"{target} is stale: run site_demos.py"
