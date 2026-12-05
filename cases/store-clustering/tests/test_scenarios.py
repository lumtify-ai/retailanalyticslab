"""scenarios.py: the demo dial's schema (the Demo.astro contract), 15 keys, rounding, the size budget, byte
stability and a content-digest version, reading only from `result.json`; the site file's schema."""

import ast
import json
from pathlib import Path

import pytest

import scenarios
from tests import fake_result


def _schema(content: dict) -> None:
    assert set(content) == {"version", "parameters", "results"}
    p = content["parameters"]
    assert [x["name"] for x in p] == ["family", "k"]
    assert p[0]["values"] == ["S1", "S2", "S4"] and p[1]["values"] == [4, 5, 6, 7, 8]
    for x in p:
        assert x["label"] and set(x["value_labels"]) == {str(d) for d in x["values"]}
    s = content["results"]
    expected = [f"{a}|{k}" for a in p[0]["values"] for k in p[1]["values"]]
    assert list(s) == expected and len(s) == 15          # Demo.astro: the key = the values in parameter order
    for entry in s.values():
        assert set(entry) == {"summary", "rows"}
        assert list(entry["summary"]) == ["referee_ari", "stability", "smallest_cluster", "silhouette"]
        assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in entry["summary"].values())
        assert isinstance(entry["summary"]["smallest_cluster"], int)
        size = [r["stores"] for r in entry["rows"]]
        assert size == sorted(size, reverse=True) and min(size) == entry["summary"]["smallest_cluster"]
        assert [r["cluster"] for r in entry["rows"]] == list(range(1, len(size) + 1))
        assert all(isinstance(r["distinctive"], str) and r["distinctive"] for r in entry["rows"])


def test_schema_and_15_keys():
    content = scenarios.build(fake_result.result())
    _schema(content)
    assert len(content["version"]) == 12 and content["version"].isalnum()


def test_values_rounded_from_the_result():
    s = fake_result.result()
    s["demo"]["S2|6"].update(ari=0.123456, stability=0.98765, silhouette=0.2805)
    summary = scenarios.results(s)["S2|6"]["summary"]
    assert summary == {"referee_ari": 0.123, "stability": 0.988, "smallest_cluster": 1, "silhouette": 0.281}
    assert scenarios.results(s)["S2|6"]["rows"][0] == {"cluster": 1, "stores": 3,
                                                       "distinctive": "Collection · fit · regular"}


def test_missing_combination_and_missing_result_error(tmp_path):
    s = fake_result.result()
    del s["demo"]["S4|8"]
    with pytest.raises(RuntimeError, match="S4\\|8"):
        scenarios.results(s)
    with pytest.raises(RuntimeError, match="store_clustering.game"):
        scenarios.read(tmp_path / "missing.json")


def test_size_budget_byte_stability_and_version(tmp_path):
    s = fake_result.result()
    m = scenarios.text(scenarios.build(s))
    assert len(m.encode("utf-8")) < scenarios.BUDGET
    assert m == scenarios.text(scenarios.build(fake_result.result()))
    s["demo"]["S1|4"]["ari"] = 0.1
    assert scenarios.build(s)["version"] != json.loads(m)["version"]            # the version a digest of the content
    with pytest.raises(ValueError, match="budget"):
        scenarios.text({"x": "y" * scenarios.BUDGET})
    path = scenarios.write(scenarios.build(s), tmp_path / "d.json")
    assert json.loads(path.read_text(encoding="utf-8"))["results"] == scenarios.results(s)
    assert b"\r\n" not in path.read_bytes()


def test_feature_name():
    a = scenarios.feature_name
    assert a("mix/Basic+NOS/price_segment/entry") == "Basic+NOS · price segment · entry"
    assert a("mix_in_stock/Collection/subcategory/Jeans") == "Collection · subcategory · Jeans (per in-stock day)"
    assert a("size/3") == "size order 3" and a("season/07") == "July share"
    assert a("scale/log_area_sqm") == "m²" and a("scale/log_daily_revenue") == "daily revenue"   # features._scale
    assert a("unknown") == "unknown"


def test_site_file_schema():
    """The site file (in git) fits the schema and the budget; its version is a digest of the content."""
    path = scenarios.TARGET
    if not path.is_file():
        pytest.skip("the demo file not produced yet (scenarios.py)")
    content = json.loads(path.read_text(encoding="utf-8"))
    _schema(content)
    assert path.stat().st_size < scenarios.BUDGET
    assert content["version"] == scenarios._version({"parameters": content["parameters"],
                                                     "results": content["results"]})


def test_does_not_import_the_clustering_or_the_data():
    tree = ast.parse(Path(scenarios.__file__).read_text(encoding="utf-8"))
    names = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            names.add(d.module or "")
    assert not any(a.startswith(("store_clustering", "perakende_veri", "retail_analytics", "retail_lab_data", "duckdb"))
                   for a in names), names


def test_measure_names_are_the_sites():
    """The summary's measure names are the site's (`site/src/components/Demo.astro`, `LABELS`)."""
    demo = Path(scenarios.ROOT).parents[1] / "site" / "src" / "components" / "Demo.astro"
    if not demo.is_file():
        pytest.skip("no site component")
    text = demo.read_text(encoding="utf-8")
    assert all(f"{m}:" in text for m in scenarios.SUMMARY_METRICS)
