"""game.py: the schema of `clusters.json` in git (Initial Allocation path 0 reads it), `clusters_record`, the code
digest, the JSON conversion, the ablation families' columns, the city → climate agreement. The run itself (real
data, ~3–4 min) by hand: `python -m store_clustering.game`."""

import json

import numpy as np
import pandas as pd
import pytest

from store_clustering import features, game, learn, ordering, rules
from tests import fake_result


def clusters_schema(k: dict) -> None:
    """The `clusters.json` contract: scope, K1–K4 (every store of the scope), the recommendation (the clustered) +
    the new-store assignment, the hidden segment separate and labelled."""
    assert set(k) == {"version", "decision_day", "code", "scope", "rule", "ml", "measured_hidden_segment"}
    assert k["version"] == game.RECORD_VERSION
    cl, new = k["scope"]["clustered"], k["scope"]["new"]
    every = set(cl) | set(new)
    assert cl == ordering.sort_values(cl, "store_id") and not set(cl) & set(new)
    assert set(k["rule"]) == set(game.RULES)
    for name, r in k["rule"].items():
        assert set(r) == {"name", "label", "identity"} and set(r["label"]) == every, name
        assert r["identity"] == learn.partition_identity(pd.Series(r["label"]))
    assert all(k["rule"]["k2"]["label"][m] == "C" for m in new)
    ml = k["ml"]
    assert set(ml) == {"family", "method", "k", "identity", "feature_identity", "label", "new_store"}
    assert ml["family"] in features.FAMILIES and ml["method"] in learn.METHODS
    assert sorted(ml["label"]) == sorted(cl)
    labels = set(ml["label"].values())
    assert labels == set(range(ml["k"]))                              # canonical 0..k−1
    assert ml["identity"] == learn.partition_identity(pd.Series(ml["label"]))
    ns = ml["new_store"]
    assert ns["method"] == "knn" and sorted(ns["assignment"]) == sorted(new) and set(ns["assignment"].values()) <= labels
    g = k["measured_hidden_segment"]
    assert "MEASUREMENT ONLY" in g["note"] and set(g["label"]) == every
    assert not {"outlet", "online"} & set(g["label"].values())


def test_clusters_record_schema_fake():
    s = fake_result.result()
    k = game.clusters_record(s)
    clusters_schema(k)
    assert k["ml"]["new_store"]["assignment"] == {"S09": 0}
    assert json.loads(game.text(k)) == k


def test_clusters_json_schema():
    """The file in git (the decision day, real data)."""
    if not game.CLUSTERS.is_file():
        pytest.skip("clusters.json not produced yet (python -m store_clustering.game)")
    k = json.loads(game.CLUSTERS.read_text(encoding="utf-8"))
    clusters_schema(k)
    assert k["decision_day"] == "2025-02-07"
    assert len(k["scope"]["clustered"]) == 67 and sorted(k["scope"]["new"]) == ["S027", "S041"]
    assert b"\r\n" not in game.CLUSTERS.read_bytes()


def test_clusters_json_same_as_result():
    """If `output/result.json` exists the file in git equals the one produced from it (the report's conservation
    checks it too)."""
    if not (game.RESULT.is_file() and game.CLUSTERS.is_file()):
        pytest.skip("no run output")
    s = json.loads(game.RESULT.read_text(encoding="utf-8"))
    assert json.loads(game.CLUSTERS.read_text(encoding="utf-8")) == game.clusters_record(s)


def test_code_digest_independent_of_line_ending_dependent_on_content(tmp_path):
    (tmp_path / "a.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / "b.py").write_bytes(b"z = 3\n")
    o = game.code_digest(tmp_path)
    (tmp_path / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert game.code_digest(tmp_path) == o
    (tmp_path / "b.py").write_bytes(b"z = 4\n")
    assert game.code_digest(tmp_path) != o
    assert len(game.code_digest()) == 64


def test_data_fingerprint(tmp_path):
    assert game.data_fingerprint(tmp_path / "missing.duckdb") == ["missing", "missing.duckdb"]
    (tmp_path / "v.duckdb").write_bytes(b"1234")
    fp = game.data_fingerprint(tmp_path / "v.duckdb")
    assert fp[:2] == ["v.duckdb", 4] and isinstance(fp[2], int)


def test_json_conversion():
    x = game._j({"a": np.int64(3), "b": np.float64("nan"), "c": (1, np.bool_(True)), 4: pd.Timestamp("2025-02-07"),
                 "d": [np.float32(0.5)]})
    assert x == {"a": 3, "b": None, "c": [1, True], "4": "2025-02-07", "d": [0.5]}
    json.dumps(x)


def test_ablation_families_block_columns():
    cols = (["mix/Collection/fit/regular", "size/1", "season/01", "scale/log_area_sqm"]
            + ["mix_in_stock/Collection/fit/regular", "size_in_stock/1", "season_in_stock/01"])
    X = {"S5": pd.DataFrame([[1.0] * 4], columns=cols[:4]), "S4": pd.DataFrame([[1.0] * 3], columns=cols[4:])}
    T, b = game.family_table(X, "S1+scale")
    assert b == ("mix", "scale") and list(T.columns) == ["mix/Collection/fit/regular", "scale/log_area_sqm"]
    T, b = game.family_table(X, "S1_in_stock")
    assert b == ("mix_in_stock",) and list(T.columns) == ["mix_in_stock/Collection/fit/regular"]
    for name, (base, blocks) in game.ABLATION_FAMILIES.items():
        assert set(blocks) <= set(features.FAMILIES[base]), name
    assert set(game.DEMO_FAMILIES) <= set(game.ABLATION_FAMILIES)


def test_city_climate_agreement():
    m = pd.DataFrame({"store_id": ["A", "B", "C", "D", "ONL"], "city": ["Istanbul", "Istanbul", "Izmir", "Van", "x"],
                      "type": ["Mall", "Outlet", "Mall", "High Street", "Online"]})
    g = pd.DataFrame({"store_id": ["A", "B", "C", "D", "ONL"],
                      "climate": ["temperate", "temperate", "temperate", "cold", "?"]})
    u = game.city_climate_agreement(m, g)
    assert (u["cities"], u["matching"]) == (3, 2)
    assert u["differing"] == [{"city": "Izmir", "case": "warm_coast", "simulator": ["temperate"]}]


def test_city_climate_agreement_cities_in_the_turkish_order():
    """The cities in the order of their Turkish names (İstanbul and İzmir after every ASCII name)."""
    m = pd.DataFrame({"store_id": ["A", "B", "C"], "city": ["Izmir", "Van", "Istanbul"], "type": ["Mall"] * 3})
    g = pd.DataFrame({"store_id": ["A", "B", "C"], "climate": ["temperate", "continental", "continental"]})
    u = game.city_climate_agreement(m, g)
    assert [d["city"] for d in u["differing"]] == ["Van", "Istanbul", "Izmir"]


def test_rules_list_with_the_rules_module():
    assert game.RULES == ("k1", "k2", "k3", "k4")
    assert all(callable(getattr(rules, f)) for f in ("region", "volume_grade", "region_grade", "location"))


def test_read_clusters_gives_the_hidden_only_in_measurement(tmp_path):
    path = tmp_path / "clusters.json"
    path.write_text(game.text(game.clusters_record(fake_result.result())), encoding="utf-8")
    k = game.read_clusters(path)
    assert game.HIDDEN_FIELD not in k and set(k) == {"version", "decision_day", "code", "scope", "rule", "ml"}
    assert "hidden" not in json.dumps(k, ensure_ascii=False)
    assert game.read_clusters(path, measure=True)[game.HIDDEN_FIELD]["label"]["S01"] == "metro_young"
    with pytest.raises(FileNotFoundError, match="store_clustering.game"):
        game.read_clusters(tmp_path / "missing.json")
    path.write_text(json.dumps({"version": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        game.read_clusters(path)
