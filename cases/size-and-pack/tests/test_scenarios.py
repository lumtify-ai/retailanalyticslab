"""scenarios.py: the demo file's schema, the combination map (a run or a twin with the same
design), the size budget, determinism. No real data.

The Turkish test reads the fake report inputs (`tests/sahte_rapor.girdiler`); `scenarios` reads
only the path-0 arms of `game.json` and the `k_curve` of `analysis.json`, so this port builds
those parts here, with the fake report's values (four stores, its patterns, assignments, K curve
and metrics), and stays independent of the report's fake inputs.
"""

import copy
import json

import pytest

import scenarios

STORES = ("S1", "S2", "S3", "S4")
PATTERNS = {"p1": ["1-1-2-2-1"], "p2": ["1-1-2-2-1", "1-2-2-1-1"], "p1_12": ["1-3-4-3-1"],
            "p3_12": ["1-2-3-4-2", "1-3-4-3-1", "2-3-4-2-1"], "pm_12": ["1-2-3-4-2", "1-3-4-3-1", "2-3-4-2-1"],
            "p2_12": ["1-2-4-3-2", "2-3-4-2-1"]}
ASSIGNMENT = {"p1": dict.fromkeys(STORES, "1-1-2-2-1"),
              "p2": {"S1": "1-1-2-2-1", "S2": "1-1-2-2-1", "S3": "1-1-2-2-1", "S4": "1-2-2-1-1"},
              "p1_12": dict.fromkeys(STORES, "1-3-4-3-1"),
              "p3_12": {"S1": "1-2-3-4-2", "S2": "1-2-3-4-2", "S3": "1-3-4-3-1", "S4": "2-3-4-2-1"},
              "p2_12": {"S1": "1-2-4-3-2", "S2": "1-2-4-3-2", "S3": "1-2-4-3-2", "S4": "2-3-4-2-1"}}
ASSIGNMENT["pm_12"] = ASSIGNMENT["p3_12"]
# arm → (first-4-weeks availability, size loss, broken sets, gross profit) difference to Lumoda
EFFECT = {"p1": (0.31, -1.2, -2.0, 50_000), "p2": (0.42, -1.5, -2.2, 70_000), "p1_12": (0.2, -4.0, -3.0, 300_000),
          "p3_12": (0.5, -6.0, -3.5, 350_000), "p2_12": (0.4, -5.0, -3.2, 320_000)}


def _metrics(arm: str) -> dict:
    d4, sl, br, gp = EFFECT[arm]
    return {"availability_first4": 80.0 + d4, "size_loss_share_first4": 40.04 + sl,
            "broken_pair_share_pct_first4": 30.0 + br, "gross_profit_try": 100_000_000.0 + gp}


def _k(units, K, patterns, per_pack, same=None):
    return {"units": units, "K": K, "patterns": patterns, "total_mismatch": per_pack * 1000, "per_pack": per_pack,
            "is_optimal": None if K == "lumoda" else True, "method": None if K == "lumoda" else "full",
            "dc_feasible": None if K == "lumoda" else True, "same": same}


def inputs() -> dict:
    runs = {arm: {"name": arm, "path": 0, "arm": arm, "patterns": list(PATTERNS[arm]),
                  "assignment": dict(ASSIGNMENT[arm]), "metrics": _metrics({"pm_12": "p3_12"}.get(arm, arm)),
                  **({"same": "p3_12"} if arm == "pm_12" else {})}
            for arm in PATTERNS}
    k_curve = [_k(7, "lumoda", ["1-2-2-1-1"], 0.95), _k(7, 1, PATTERNS["p1"], 0.85), _k(7, 2, PATTERNS["p2"], 0.58),
               _k(7, 3, PATTERNS["p2"], 0.58, 2), _k(7, 4, PATTERNS["p2"], 0.58, 2),
               _k(7, "store", PATTERNS["p2"], 0.58, 2), _k(12, 1, PATTERNS["p1_12"], 1.31),
               _k(12, 2, PATTERNS["p2_12"], 0.68), _k(12, 3, PATTERNS["p3_12"], 0.55),
               _k(12, 4, PATTERNS["p3_12"], 0.55, 3), _k(12, "store", PATTERNS["p3_12"], 0.55, 3)]
    return {"game": {"scale": "full", "runs": runs}, "analysis": {"k_curve": k_curve}}


def _build(g=None):
    g = inputs() if g is None else g
    return scenarios.build_content(g["game"], g["analysis"])


def test_demo_schema_and_size(tmp_path):
    d = _build()
    assert list(d) == ["version", "parameters", "twins", "results"] and len(d["version"]) == 12
    names = [p["name"] for p in d["parameters"]]
    assert names == ["pack_types", "pack_size"]
    values = [[str(x) for x in p["values"]] for p in d["parameters"]]
    assert values == [["1", "2", "3", "4", "store"], ["7", "12"]]
    for p in d["parameters"]:                       # Demo.astro: a label for every value
        assert set(p["value_labels"]) == {str(x) for x in p["values"]}
    for k, r in d["results"].items():
        part = k.split("|")
        assert len(part) == 2 and part[0] in values[0] and part[1] in values[1]
        assert list(r["summary"]) == list(scenarios.SUMMARY_METRICS)
        assert all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in r["summary"].values())
        assert isinstance(r["summary"]["gross_profit_try"], int)
        assert r["rows"] and all(set(x) == {"pattern", "stores", "run", "same"} for x in r["rows"])
        assert sum(x["stores"] for x in r["rows"]) == len(STORES)
    path = scenarios.write(d, tmp_path / "size-and-pack.json")
    assert path.stat().st_size < scenarios.BUDGET
    assert json.loads(path.read_text(encoding="utf-8")) == d
    with pytest.raises(ValueError, match="budget"):
        scenarios.text({**d, "padding": "x" * scenarios.BUDGET})


def test_demo_combination_map():
    """A combination that was not run takes the run of the smallest K with the same design in the
    K curve (4|7 → p2, 4|12 → p3_12; written in `twins`); the 12-unit K = 2 is its own run p2_12
    (R21)."""
    file = _build()
    d = file["results"]
    assert list(d) == ["1|7", "1|12", "2|7", "2|12", "3|7", "3|12", "4|7", "4|12", "store|7", "store|12"]
    assert file["twins"] == {"3|7": "2|7", "4|7": "2|7", "4|12": "3|12", "store|7": "2|7", "store|12": "3|12"}
    assert d["4|7"]["rows"][0]["run"] == "p2" and d["4|12"]["rows"][0]["run"] == "p3_12"
    assert d["2|12"]["rows"][0]["run"] == "p2_12" and d["2|12"]["rows"][0]["same"] is None
    assert d["3|7"]["rows"][0] | {"pattern": None, "stores": None} == {"pattern": None, "stores": None, "run": "p2",
                                                                       "same": "K = 2"}
    assert d["store|12"]["rows"][0]["run"] == "p3_12" and d["store|12"]["rows"][0]["same"] == "K = 3"
    assert d["2|7"]["rows"][0]["same"] is None
    assert d["3|7"]["summary"] == d["2|7"]["summary"] == d["store|7"]["summary"]
    g = inputs()
    assert scenarios.missing(g["analysis"]["k_curve"]) == []
    o = g["game"]["runs"]["p2"]["metrics"]
    assert d["2|7"]["summary"]["size_loss_share_first4"] == scenarios.round_value(o["size_loss_share_first4"], 1)


def test_demo_every_choice_has_a_result():
    """Every combination of the interface (Demo.astro: the product of the parameters' values) is in
    `results`: no dead choice."""
    d = _build()
    choices = {f"{K}|{a}" for K in d["parameters"][0]["values"] for a in d["parameters"][1]["values"]}
    assert choices == set(d["results"]) and len(choices) == 10


def test_demo_rows_most_stores_first():
    d = _build()["results"]
    assert [r["pattern"] for r in d["2|7"]["rows"]] == ["1-1-2-2-1", "1-2-2-1-1"]
    assert [r["stores"] for r in d["3|12"]["rows"]] == [2, 1, 1]
    assert [r["pattern"] for r in d["3|12"]["rows"]] == ["1-2-3-4-2", "1-3-4-3-1", "2-3-4-2-1"]


def test_round_value_single_rounding():
    assert scenarios.round_value(58.449, 1) == 58.5          # 58.45 first, then 58.5 (half up once)
    assert scenarios.round_value(2.2449, 1) == 2.2
    assert scenarios.round_value(535940376.5, 0) == 535940377


def test_demo_deterministic_and_missing_run():
    assert _build() == _build()
    g = inputs()
    g2 = copy.deepcopy(g)
    g2["game"]["runs"]["p1"]["metrics"]["gross_profit_try"] += 1
    assert scenarios.build_content(g2["game"], g2["analysis"])["version"] != _build(g)["version"]
    del g2["game"]["runs"]["p3_12"]
    with pytest.raises(RuntimeError, match="p3_12"):
        scenarios.build_content(g2["game"], g2["analysis"])
    with pytest.raises(RuntimeError, match="does not exist"):
        scenarios._read(scenarios.OUTPUT / "missing.json", "x")
