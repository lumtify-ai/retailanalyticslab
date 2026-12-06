"""scenarios.py: the demo file's schema, 18 combinations, the cards' single rounding, the size budget (spec §8).

Ported from the Turkish `tests/test_senaryolar.py`."""

import json
import re

import pytest

import fake_report
import report
import scenarios


def test_demo_schema_and_size(tmp_path):
    o = fake_report.inputs()["game"]
    d = scenarios.build(o)
    assert set(d) == {"version", "parameters", "twins", "results"} and d["twins"] == {}
    assert re.fullmatch(r"[0-9a-f]{12}", d["version"])
    assert [p["name"] for p in d["parameters"]] == ["arm", "season"]
    arms, seasons = (p["values"] for p in d["parameters"])
    assert arms == ["lumoda", "uniform", "rule", "opt_trap", "opt_calendar", "opt"] and seasons == ["summer", "winter", "total"]
    for p in d["parameters"]:
        assert set(p["value_labels"]) == set(map(str, p["values"]))
    labels = " ".join(v for p in d["parameters"] for v in p["value_labels"].values())
    assert not re.search(r"\b(SS|AW)\d\d\b", labels + " ".join(seasons))           # no season code on the page
    assert list(d["results"]) == [f"{k}|{z}" for k in arms for z in seasons] and len(d["results"]) == 18
    for a, r in d["results"].items():
        assert set(r) == {"summary", "rows"} and list(r["summary"]) == list(scenarios.CARDS)
        assert all(isinstance(x, float) and round(x, 1) == x for x in r["summary"].values())
        assert r["rows"] and all(set(x) == {"run"} for x in r["rows"])
    assert all(d["results"][f"lumoda|{z}"]["summary"]["contribution_gap_mtry"] == 0.0 for z in seasons)
    lu, op = o["runs"]["lumoda"]["metrics"]["SS25"], o["runs"]["opt_SS25"]["metrics"]
    sm = d["results"]["opt|summer"]["summary"]
    assert sm["contribution_gap_mtry"] == report.diff1(lu["contribution"] / 1e6, op["contribution"] / 1e6)
    assert sm["dead_stock_k"] == report.rnd(op["dead_stock_units"] / 1e3, 1)
    assert scenarios.summary({**op, "dead_stock_units": 175_349.0}, lu)["dead_stock_k"] == 175.3   # a double rounding gives 175.4
    assert sm["markdown_mtry"] == report.one_decimal(report.rnd(op["markdown_try"] / 1e6, 2))
    assert list(d["results"]["lumoda|summer"]["summary"]) == ["contribution_gap_mtry", "dead_stock_k", "markdown_mtry",
                                                              "fp_str", "end_str"]
    assert sm["fp_str"] == report.one_decimal(report.rnd(op["full_price_str"], 2))     # not Initial allocation's full_price_str key
    t = o["totals"]["0"]["rule"]["metrics"]
    assert d["results"]["rule|total"]["summary"]["end_str"] == report.one_decimal(report.rnd(t["end_str"], 2))
    path = scenarios.write(d, tmp_path / "demo.json")
    assert path.stat().st_size < scenarios.BUDGET and json.loads(path.read_text(encoding="utf-8")) == d
    assert scenarios.build(o) == d                                                  # the same content byte for byte


def test_demo_missing_run_error():
    o = fake_report.inputs()["game"]
    del o["runs"]["rule_AW24"]
    with pytest.raises(RuntimeError, match="rule_AW24"):
        scenarios.build(o)
    o = fake_report.inputs()["game"]
    del o["totals"]["0"]["opt"]
    with pytest.raises(RuntimeError, match=r"opt\|total"):
        scenarios.build(o)


def test_demo_budget(monkeypatch):
    monkeypatch.setattr(scenarios, "BUDGET", 100)
    with pytest.raises(ValueError, match="exceeds the budget"):
        scenarios.text(scenarios.build(fake_report.inputs()["game"]))


def test_demo_keys_are_the_site_s():
    """The dial's measures are the names the site's Demo component labels (`site/src/components/Demo.astro`,
    `site/src/lib/demoFormat.ts`, glossary/library.tsv kind `measure`)."""
    from pathlib import Path
    demo = (Path(scenarios.ROOT).parents[1] / "site" / "src" / "components" / "Demo.astro").read_text(encoding="utf-8")
    for card in scenarios.CARDS:
        assert f"{card}:" in demo, card
