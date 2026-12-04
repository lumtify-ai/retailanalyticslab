import json
from pathlib import Path

import pytest

from repeat_order import prepare


def test_daily_path_names_the_command_when_missing(tmp_path):
    with pytest.raises(RuntimeError, match="repeat_order.prepare"):
        prepare.daily_path(tmp_path)


def test_daily_path_stale_window(tmp_path):
    (tmp_path / prepare.DAILY).write_bytes(b"")
    (tmp_path / prepare.SOURCE).write_text(json.dumps({"window": ["2024-01-01", "2024-12-31"]}),
                                           encoding="utf-8")
    with pytest.raises(RuntimeError, match="window"):
        prepare.daily_path(tmp_path)
    (tmp_path / prepare.SOURCE).write_text(
        json.dumps({"window": prepare._window_trace(), "code": prepare.code_digest()}), encoding="utf-8")
    assert prepare.daily_path(tmp_path) == tmp_path / prepare.DAILY


@pytest.mark.data
def test_multiplier_finder_neutral_without_a_closed_season():
    import pandas as pd
    from retail_analytics.multipliers import Multipliers

    from repeat_order import source

    if not source.DATABASE.exists():
        pytest.skip("no v4 data")
    con = source.connect()
    try:
        try:
            path = prepare.daily_path(con=con)
        except RuntimeError as e:
            pytest.skip(str(e))
        find = prepare.multiplier_finder(con, path)
        n = find(pd.Timestamp("2023-03-13"))                          # SS23 wave 1, h = 4
        empty = Multipliers()
        assert (n.weekday, n.special_day, n.promotion_elasticity) == (empty.weekday, empty.special_day, {})
        assert n.life_cycle.empty and n.size_share.empty
        t = pd.Timestamp("2024-09-02")                                # AW24 wave 1, h = 2
        c = find(t)
        assert c is find(pd.Timestamp("2024-12-09"))                  # the same set: SS23, AW23, SS24
        assert c.weekday == prepare.multipliers(con, path, t).weekday and c.weekday
    finally:
        con.close()


# --- the cache depends on the code and the content (last review, item 1) -------------

class _Connection:
    def close(self):
        pass


@pytest.fixture
def fake_setup(tmp_path, monkeypatch):
    """Runs `main` without real data: writes the daily table with the bytes of
    `state["content"]`, reads the code digest from `state["code"]`."""
    state = {"content": b"table-1", "code": "code-1", "builds": 0}

    def write(con, path, window):
        state["builds"] += 1
        path.write_bytes(state["content"])
        return 1

    monkeypatch.setattr(prepare.shared, "connect", lambda db: _Connection())
    monkeypatch.setattr(prepare.shared_prepare, "write_daily", write)
    monkeypatch.setattr(prepare, "code_digest", lambda: state["code"])
    db = tmp_path / "v4.duckdb"
    db.write_bytes(b"v4")
    output = tmp_path / "output"

    def run():
        return prepare.main(["--output", str(output), "--db", str(db)])

    return state, output, run


def test_code_closure_equals_the_engines():
    from repeat_order import engine

    expected = engine.shared_closure([Path(prepare.__file__)], prepare.SHARED_ROOT, seed=())
    assert prepare.shared_closure() == expected
    assert {"prepare", "features", "source"} <= set(expected)
    assert set(prepare.code_files()) == {"repeat_order/prepare.py"} | {f"shared/{m}.py" for m in expected}


def test_code_digest_depends_on_content(tmp_path, monkeypatch):
    a = tmp_path / "a.py"
    a.write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(prepare, "code_files", lambda: {"repeat_order/prepare.py": a})
    d1 = prepare.code_digest()
    a.write_bytes(b"x = 1\r\n")                                   # line ends do not change the digest
    assert prepare.code_digest() == d1
    a.write_text("x = 2\n", encoding="utf-8")
    assert prepare.code_digest() != d1


def test_code_change_rebuilds_daily_and_deletes_multipliers(fake_setup):
    state, output, run = fake_setup
    run()
    assert state["builds"] == 1
    record = json.loads((output / prepare.SOURCE).read_text(encoding="utf-8"))
    assert record["code"] == "code-1" and record["daily_sha256"] == prepare.content_digest(output / prepare.DAILY)
    mult = output / "multipliers_SS23.pkl"
    mult.write_bytes(b"c")
    run()                                                         # same code, same v4: untouched
    assert state["builds"] == 1 and mult.exists()
    assert prepare.daily_path(output) == output / prepare.DAILY

    state["code"] = "code-2"
    with pytest.raises(RuntimeError, match="other code"):
        prepare.daily_path(output)
    run()
    assert state["builds"] == 2 and not mult.exists()
    assert json.loads((output / prepare.SOURCE).read_text(encoding="utf-8"))["code"] == "code-2"
    assert prepare.daily_path(output) == output / prepare.DAILY


def test_same_content_keeps_old_file_different_replaces_it(fake_setup):
    import os

    state, output, run = fake_setup
    run()
    daily = output / prepare.DAILY
    os.utime(daily, ns=(10**18, 10**18))                          # an old mtime
    state["code"] = "code-2"                                      # code changed, output the same
    result = run()
    assert state["builds"] == 2 and result["same_content"] is True
    assert daily.stat().st_mtime_ns == 10**18                     # the learning cache is not invalidated
    assert not (output / ("new_" + prepare.DAILY)).exists()

    state["code"], state["content"] = "code-3", b"table-2"        # code changed, output changed
    result = run()
    assert result["same_content"] is False and daily.read_bytes() == b"table-2"
    assert daily.stat().st_mtime_ns != 10**18
    record = json.loads((output / prepare.SOURCE).read_text(encoding="utf-8"))
    assert record["daily_sha256"] == prepare.content_digest(daily)


def test_v4_file_change_rebuilds(fake_setup, tmp_path):
    state, output, run = fake_setup
    run()
    (tmp_path / "v4.duckdb").write_bytes(b"v4 new version")
    state["content"] = b"table-new"
    run()
    assert state["builds"] == 2 and (output / prepare.DAILY).read_bytes() == b"table-new"
