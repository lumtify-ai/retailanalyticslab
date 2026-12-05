"""`story_run`: the command line, `run` and `record` (a toy world; the real data in `test_story.py`).

`inputs` (the real v4) and `referee.hidden_segment` (the v4 world) are monkeypatched; only the wiring is tested.
"""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from store_clustering import story_run as run_
from test_story import features_build, hidden_build, labels_build, scope_build


def toy_inputs() -> dict:
    k = scope_build()
    k["name"] = "Store " + k["store_id"]
    k["type"] = "Mall"
    k["area_sqm"] = 400
    rules, ml = labels_build()
    kd = k.loc[k["clusterable"], "store_id"]
    rec = SimpleNamespace(family="S1", method="kmeans", k=2, identity="abc", label=ml.loc[kd])
    return {"scope": k, "features": features_build().loc[kd], "k1": None, "k2": rules["k2"],
            "k3": rules["k3"], "k4": pd.Series("metro", index=scope_build()["store_id"]),
            "revenue": pd.Series(1e6, index=scope_build()["store_id"]), "recommendation": rec}


def test_arguments_default():
    a = run_.arguments([])
    assert a.no_hidden is False and a.force is None and a.output == run_.PATH


def test_arguments_no_hidden_and_force():
    a = run_.arguments(["--no-hidden", "--force", "I1, I2,I2,A1", "--output", "x.json"])
    assert a.no_hidden is True and a.force == (("I1", "I2"), ("I2", "A1")) and str(a.output) == "x.json"


@pytest.mark.parametrize("force", ["I1,I2,I3", "I1,I2,I3,A1,A2", "I1,I2,,A1"])
def test_arguments_force_needs_four_stores(force, capsys):
    with pytest.raises(SystemExit) as e:
        run_.arguments(["--force", force])
    assert e.value.code == 2 and "four stores" in capsys.readouterr().err


def test_run_and_record(monkeypatch):
    g = toy_inputs()
    monkeypatch.setattr(run_.referee, "hidden_segment", lambda *a, **k: hidden_build())
    h, without, hidden_s = run_.run(g)
    assert (without.pair1, without.pair2) == (h.pair1, h.pair2) and h.verification is not None
    assert hidden_s.equals(hidden_build())
    out = run_.record(g, h, without, hidden_s)
    assert out["same_without_referee"] is True
    assert out["ml"] == {"family": "S1", "method": "kmeans", "k": 2, "identity": "abc"}
    assert set(out["stores"]) == {*h.pair1, *h.pair2}
    m = out["stores"][h.pair1[0]]
    assert m["hidden_segment"] == hidden_build()[h.pair1[0]] and m["ml_cluster"] in (0, 1) and m["k2"] in "ABC"
    assert set(out["alternative"]["stores"]) == {*h.alternative.pair1, *h.alternative.pair2}
    assert out["items"][0]["reading"].startswith("the share of ")
    json.dumps(out, ensure_ascii=False)


def test_run_without_hidden(monkeypatch):
    g = toy_inputs()

    def forbidden(*a, **k):
        raise AssertionError("the referee must not be called")
    monkeypatch.setattr(run_.referee, "hidden_segment", forbidden)
    h, without, hidden_s = run_.run(g, hidden=False)
    assert without is None and hidden_s is None and h.verification is None
    out = run_.record(g, h, without, hidden_s)
    assert out["same_without_referee"] is None
    assert all("hidden_segment" not in m for m in out["stores"].values())


def test_main_writes(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(run_, "inputs", toy_inputs)
    monkeypatch.setattr(run_.referee, "hidden_segment", lambda *a, **k: hidden_build())
    path = tmp_path / "sub" / "story.json"
    assert run_.main(["--output", str(path), "--force", "I1,I2,I2,A1"]) == 0
    out = json.loads(path.read_text(encoding="utf-8"))
    assert out["pair1"] == ["I2", "I1"] and out["pair2"] == ["I2", "A1"]      # the shared store (I2) first
    assert out["relaxed"][0] == "forced" and out["alternative"] is None
    assert "story:" in capsys.readouterr().out
    path2 = tmp_path / "no_hidden.json"
    assert run_.main(["--output", str(path2), "--no-hidden"]) == 0
    out2 = json.loads(path2.read_text(encoding="utf-8"))
    assert out2["verification"] is None and out2["same_without_referee"] is None
