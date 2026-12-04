"""The resume key of `paths.json`: a finished path is skipped only if it was written
with the same code."""

import json

import pytest

from repeat_order import paths

GAME = ("AW24", "SS25")


def _season(d: float) -> dict:
    return {c: {"d_profit": d} for c in ("recommend|b", "current|b", "current|a", "frr3|b")}


@pytest.fixture
def fake(monkeypatch, tmp_path):
    state = {"code": "code-1", "run": []}

    def run_path(path, best, base):
        state["run"].append(path)
        return {"path": path, "season": {G: _season(float(path)) for G in GAME},
                "keys": {"recommend|b": f"key-{path}"}, "duration": 0.0}

    monkeypatch.setattr(paths, "run_path", run_path)
    monkeypatch.setattr(paths, "code_digest", lambda: state["code"])
    monkeypatch.setattr(paths.game, "GAME", GAME)
    output = tmp_path / "paths.json"
    return state, output, lambda: paths.run(n=2, base=7, best="b", output=output)


def test_path_finished_with_the_same_code_is_skipped(fake):
    state, output, run = fake
    run()
    assert state["run"] == [0, 1]
    record = json.loads(output.read_text(encoding="utf-8"))
    assert all(v["code"] == "code-1" for v in record["paths"].values())
    assert record["paths"]["1"]["keys"] == {"recommend|b": "key-1"}
    run()
    assert state["run"] == [0, 1]


def test_path_recomputed_when_the_code_changes(fake):
    state, output, run = fake
    run()
    state["code"] = "code-2"
    run()
    assert state["run"] == [0, 1, 0, 1]
    assert all(v["code"] == "code-2" for v in json.loads(output.read_text(encoding="utf-8"))["paths"].values())


def test_old_record_without_code_is_recomputed(fake):
    state, output, run = fake
    old = {"base": 7, "n": 2, "best": "b",
           "paths": {str(p): {"path": p, "season": {G: _season(9.0) for G in GAME}} for p in (0, 1)}}
    output.write_text(json.dumps(old), encoding="utf-8")
    run()
    assert state["run"] == [0, 1]


def test_code_digest_depends_on_the_measurement(monkeypatch, tmp_path):
    d1 = paths.code_digest()
    fake_metrics = tmp_path / "metrics.py"
    fake_metrics.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(paths.metrics, "__file__", str(fake_metrics))
    assert paths.code_digest() != d1
