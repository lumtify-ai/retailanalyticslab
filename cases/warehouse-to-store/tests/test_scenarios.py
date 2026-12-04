"""scenarios.py: the demo dial's schema, 27 keys, size budget, reading from the cache only."""

import ast
import json
from pathlib import Path

import pytest

import scenarios


def _metrics(i: int) -> dict:
    return {"availability": 60.0 + i / 7, "lost_sales_rate": 30.04, "days_to_sale": 5.55,
            "store_stock_end": 123456.6, "picking_cost_try": 7654321.4, "broken_pair_share_pct": 80.123,
            "demand_units": 1.0}


def _fake(tmp_path: Path, missing_cache: str | None = None) -> tuple[dict, Path]:
    cache = tmp_path / "runs"
    runs = {}
    i = 0
    for a in scenarios.BUY_LEVELS:
        for m in scenarios.METHODS:
            for c in scenarios.CAPS:
                name = scenarios.run_name(a, m, c)
                k = f"{i:02d}" + "f" * 62
                runs[name] = {"key": k, "metrics": _metrics(i)}
                if name != missing_cache:
                    d = cache / f"{name}_{k[:20]}"
                    d.mkdir(parents=True)
                    (d / "meta.json").write_text(json.dumps({"key": k}), encoding="utf-8")
                i += 1
    return {"runs": runs}, cache


def test_run_name_same_as_the_game_grid():
    assert scenarios.run_name(40, "forecast_floor", "tight") == "demo_forecast_floor_a040_tight"
    assert scenarios.run_name(100, "rule", "unconstrained") == "demo_rule_a100_unconstrained"


def test_schema_and_27_keys(tmp_path):
    game, cache = _fake(tmp_path)
    content = scenarios.build(game, cache=cache, version="abc 2026-01-01")
    assert set(content) == {"version", "parameters", "results"}
    p = content["parameters"]
    assert [x["name"] for x in p] == ["buy_level", "method", "cap"]
    assert p[0]["values"] == [40, 70, 100] and set(p[0]["value_labels"]) == {"40", "70", "100"}
    assert p[1]["values"] == ["rule", "forecast_floor", "forecast"]
    assert p[2]["values"] == ["unconstrained", "loose", "tight"]
    for x in p:
        assert x["label"] and set(x["value_labels"]) == {str(d) for d in x["values"]}
    s = content["results"]
    assert len(s) == 27
    assert list(s)[0] == "40|rule|unconstrained" and list(s)[-1] == "100|forecast|tight"
    for k, entry in s.items():
        a, m, c = k.split("|")
        assert int(a) in scenarios.BUY_LEVELS and m in scenarios.METHODS and c in scenarios.CAPS
        assert set(entry) == {"summary", "rows"} and entry["rows"] == []
        assert set(entry["summary"]) == {"availability", "lost_sales_rate", "days_to_sale", "closing_store_stock",
                                         "picking_cost_try", "broken_pair_share_pct"}


def test_measures_are_the_sites():
    """Every demo measure has a label on the site (Demo.astro's `LABELS`)."""
    demo = (scenarios.ROOT.parents[1] / "site" / "src" / "components" / "Demo.astro").read_text(encoding="utf-8")
    for m in scenarios.SUMMARY_METRICS:
        assert f"  {m}: '" in demo, m


def test_values_rounded_from_the_metric(tmp_path):
    game, cache = _fake(tmp_path)
    oz = scenarios.results(game, cache)["40|rule|loose"]["summary"]   # i = 1
    assert oz == {"availability": round(60 + 1 / 7, 1), "lost_sales_rate": 30.0, "days_to_sale": 5.5,
                  "closing_store_stock": 123457, "picking_cost_try": 7654321, "broken_pair_share_pct": 80.1}
    assert isinstance(oz["closing_store_stock"], int)


def test_run_not_in_cache_error(tmp_path):
    game, cache = _fake(tmp_path, missing_cache="demo_forecast_a070_loose")
    with pytest.raises(RuntimeError, match="demo_forecast_a070_loose"):
        scenarios.results(game, cache)


def test_unmeasured_run_error(tmp_path):
    game, cache = _fake(tmp_path)
    del game["runs"]["demo_rule_a100_tight"]
    with pytest.raises(RuntimeError, match="game.json"):
        scenarios.results(game, cache)


def test_cache_with_a_different_key_error(tmp_path):
    game, cache = _fake(tmp_path)
    game["runs"]["demo_rule_a040_tight"]["key"] = game["runs"]["demo_rule_a040_tight"]["key"][:20] + "0" * 44
    with pytest.raises(RuntimeError, match="demo_rule_a040_tight"):
        scenarios.results(game, cache)


def test_size_budget(tmp_path):
    game, cache = _fake(tmp_path)
    m = scenarios.text(scenarios.build(game, cache=cache, version="x"))
    assert len(m.encode("utf-8")) < scenarios.BUDGET
    with pytest.raises(ValueError, match="budget"):
        scenarios.text({"x": "y" * scenarios.BUDGET})


def test_does_not_import_the_engine():
    tree = ast.parse(Path(scenarios.__file__).read_text(encoding="utf-8"))
    names = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            names.add(d.module or "")
    assert not any(a.startswith(("warehouse_to_store", "perakende_veri", "retail_lab_data")) for a in names), names
