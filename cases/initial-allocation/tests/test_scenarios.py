"""scenarios.py: the demo dial's schema, 12 keys, size budget, reading from the cache only,
key agreement with `game.demo_map`."""

import ast
import json
import re
from pathlib import Path

import pytest

import scenarios
from initial_allocation import constants, game

CAL = {"cap": True}


def _metrics(i: int) -> dict:
    return {"availability": 60.0 + i / 7, "full_price_str": 52.04, "season_end_leftover_pct": 19.75,
            "lost_sales_rate": 35.15, "replenishment_units": 370691.6, "demand_units": 1.0}


def _resolution(arm, hold, cap=False):
    return {"arm": arm, "base": None, "hold": hold, "cap": cap, "repl": "lumoda", "schedule": False, "path": 0}


def _runs() -> dict:
    """Fake game.json records carrying the grid's demo points (an alias included)."""
    k = {"lumoda": _resolution("lumoda", 0.0), "share_equal": _resolution("equal", 0.0),
         "share_lookalike_capped": _resolution("lookalike", 0.0, True),
         "share_lookalike_uncapped": _resolution("lookalike", 0.0),
         "share_forecast_capped": _resolution("forecast", 0.0, True),
         "share_forecast_uncapped": _resolution("forecast", 0.0)}
    for t in (0.15, 0.30):
        k[f"hold_lumoda_t{round(t * 100):02d}"] = _resolution("lumoda_hold", t)
        k[f"hold_lumoda_t{round(t * 100):02d}_ros"] = {**_resolution("lumoda_hold", t), "repl": "ros"}
        k[f"hold_best_t{round(t * 100):02d}"] = _resolution("forecast", t)          # the uncapped best (R43)
        k[f"demo_equal_t{round(t * 100):02d}"] = _resolution("equal", t)
        k[f"demo_lookalike_t{round(t * 100):02d}"] = _resolution("lookalike", t)
        k[f"demo_forecast_t{round(t * 100):02d}"] = _resolution("forecast", t)
    return {name: {"resolution": c} for name, c in k.items()}


def _fake(tmp_path: Path, missing_cache: str | None = None) -> tuple[dict, Path]:
    cache = tmp_path / "runs"
    runs = _runs()
    for i, (name, e) in enumerate(runs.items()):
        k = f"{i:02d}" + "f" * 62
        e.update(key=k, metrics=_metrics(i))
        if name != missing_cache and not name.startswith("demo_forecast"):
            d = cache / f"{name}_{k[:20]}"
            d.mkdir(parents=True)
            (d / "meta.json").write_text(json.dumps({"key": k}), encoding="utf-8")
    for t in ("15", "30"):                     # demo_forecast_tNN = hold_best_tNN (Ruling R30)
        base = f"hold_best_t{t}"
        runs[f"demo_forecast_t{t}"] = {**runs[base], "same_as": base}
    dmap = game.demo_map(runs, CAL)
    return {"runs": runs, "demo": dmap}, cache


def test_map_key_same_as_game():
    assert [scenarios.map_key(t) for t in scenarios.HOLDS] == [f"{t:g}" for t in constants.DEMO_HOLD]
    assert tuple(round(100 * t) for t in constants.DEMO_HOLD) == scenarios.HOLDS


def test_schema_and_12_keys(tmp_path):
    game_k, cache = _fake(tmp_path)
    content = scenarios.build(game_k, cache=cache, version="abc1234")
    assert set(content) == {"version", "parameters", "results"} and content["version"] == "abc1234"
    p = content["parameters"]
    assert [x["name"] for x in p] == ["share", "hold"]
    assert p[0]["values"] == ["lumoda", "equal", "lookalike", "forecast"]
    assert p[1]["values"] == [0, 15, 30] and set(p[1]["value_labels"]) == {"0", "15", "30"}
    for x in p:
        assert x["label"] and set(x["value_labels"]) == {str(d) for d in x["values"]}
    r = content["results"]
    assert len(r) == 12
    assert list(r)[0] == "lumoda|0" and list(r)[-1] == "forecast|30"
    for key, entry in r.items():
        share, t = key.split("|")
        assert share in scenarios.SHARES and int(t) in scenarios.HOLDS
        assert set(entry) == {"summary", "rows"} and entry["rows"] == []
        assert set(entry["summary"]) == {"availability", "full_price_str", "end_of_season_left_pct",
                                         "lost_sales_rate", "replenishment_units"}


def test_measures_are_the_sites():
    # the demo measures are the site's names (`Demo.astro` LABELS)
    demo = (Path(scenarios.ROOT).parents[1] / "site" / "src" / "components" / "Demo.astro")
    if not demo.is_file():
        pytest.skip(f"no site component: {demo}")
    text = demo.read_text(encoding="utf-8")
    for m in scenarios.SUMMARY_METRICS:
        assert f"  {m}: " in text, m


def test_combinations_from_the_right_run(tmp_path):
    game_k, cache = _fake(tmp_path)
    k = game_k["runs"]
    r = scenarios.results(game_k, cache)
    expected = {"lumoda|0": "lumoda", "lumoda|15": "hold_lumoda_t15", "lumoda|30": "hold_lumoda_t30",
                "equal|0": "share_equal", "equal|30": "demo_equal_t30", "lookalike|0": "share_lookalike_uncapped",
                "lookalike|15": "demo_lookalike_t15", "forecast|0": "share_forecast_uncapped"}
    for key, name in expected.items():
        assert r[key]["summary"]["availability"] == round(k[name]["metrics"]["availability"], 1), key
    # forecast 15% (best = forecast): the same run of the hold axis
    assert r["forecast|15"]["summary"]["availability"] == round(k["hold_best_t15"]["metrics"]["availability"], 1)


def test_values_rounded_from_metrics(tmp_path):
    game_k, cache = _fake(tmp_path)
    oz = scenarios.results(game_k, cache)["equal|0"]["summary"]       # share_equal: i = 1
    assert oz == {"availability": round(60 + 1 / 7, 1), "full_price_str": 52.0, "end_of_season_left_pct": 19.8,
                  "lost_sales_rate": 35.1, "replenishment_units": 370692}
    assert isinstance(oz["replenishment_units"], int)


def test_alias_reads_the_bases_cache(tmp_path):
    game_k, cache = _fake(tmp_path)
    game_k["demo"]["forecast"]["0.15"] = "demo_forecast_t15"             # the alias has no folder of its own
    assert scenarios.results(game_k, cache)["forecast|15"]["summary"]


def test_run_not_in_cache_error(tmp_path):
    game_k, cache = _fake(tmp_path, missing_cache="hold_lumoda_t30")
    with pytest.raises(RuntimeError, match="hold_lumoda_t30"):
        scenarios.results(game_k, cache)


def test_unmeasured_run_and_missing_map_error(tmp_path):
    game_k, cache = _fake(tmp_path)
    del game_k["runs"]["demo_equal_t15"]
    with pytest.raises(RuntimeError, match="game.json"):
        scenarios.results(game_k, cache)
    game_k, cache = _fake(tmp_path / "b")
    game_k["demo"]["lookalike"]["0.3"] = None                          # the grid has not finished
    with pytest.raises(RuntimeError, match=re.escape("lookalike|30")):
        scenarios.results(game_k, cache)


def test_cache_with_another_key_error(tmp_path):
    game_k, cache = _fake(tmp_path)
    e = game_k["runs"]["share_equal"]
    e["key"] = e["key"][:20] + "0" * 44
    with pytest.raises(RuntimeError, match="share_equal"):
        scenarios.results(game_k, cache)


def test_size_budget_and_byte_stability(tmp_path):
    game_k, cache = _fake(tmp_path)
    m = scenarios.text(scenarios.build(game_k, cache=cache, version="x"))
    assert len(m.encode("utf-8")) < scenarios.BUDGET
    assert m == scenarios.text(scenarios.build(game_k, cache=cache, version="x"))
    with pytest.raises(ValueError, match="budget"):
        scenarios.text({"x": "y" * scenarios.BUDGET})
    path = scenarios.write(scenarios.build(game_k, cache=cache, version="x"), tmp_path / "d.json")
    assert json.loads(path.read_text(encoding="utf-8"))["results"] == scenarios.results(game_k, cache)


def test_version_carries_no_date():
    v = scenarios._version()
    assert v == "local" or (v.isalnum() and len(v) <= 12)


def test_does_not_import_the_engine():
    tree = ast.parse(Path(scenarios.__file__).read_text(encoding="utf-8"))
    names = set()
    for d in ast.walk(tree):
        if isinstance(d, ast.Import):
            names |= {a.name for a in d.names}
        elif isinstance(d, ast.ImportFrom):
            names.add(d.module or "")
    assert not any(a.startswith(("initial_allocation", "perakende_veri")) for a in names), names
