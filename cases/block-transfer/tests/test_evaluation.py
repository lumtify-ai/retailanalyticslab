from dataclasses import replace
from datetime import date

import duckdb
import pandas as pd
import pytest

from block_transfer import evaluation
from block_transfer.core.parameters import Parameters
from block_transfer.solvers.plan import Plan

DECISION = date(2025, 12, 29)
P = Parameters()


def sample_plan():
    return Plan(
        moves=pd.DataFrame([
            dict(donor="SA", receiver="SB", option_id="OPT1", units=12, w=500.0),
            dict(donor="SA", receiver="SC", option_id="OPT2", units=8, w=600.0),
        ]),
        status="optimal",
        seconds=0.01,
    )


def test_summary_metrics():
    summary = evaluation.summarise(sample_plan(), P)
    assert summary["option_count"] == 2
    assert summary["units_moved"] == 20
    assert summary["route_count"] == 2                          # SA->SB and SA->SC
    assert summary["stores_emptied"] == 1                       # one donor: SA
    assert summary["net_gain_try"] == pytest.approx(1100 - 2 * 500)  # 2 route fixed costs
    assert summary["solve_time_s"] == pytest.approx(0.01)


def test_summary_carries_status():
    assert evaluation.summarise(sample_plan(), P)["status"] == "optimal"
    at_limit = replace(sample_plan(), status="limit")
    assert evaluation.summarise(at_limit, P)["status"] == "limit"


def test_pipeline_respects_capacity_on_fixture(con):
    # In the v4 fixture the capacity gap is SB 5, SC 8 (peak − decision-day stock).
    # The OPT1 block is 12 units: it fits no receiver. OPT2 (8) fits SC.
    # Both solvers pick one move: 600 − 500 route fixed cost = 100.
    # (Route merging is tested by test_mip's small examples.)
    # Status: the MIP "optimal" within the gap tolerance; greedy claims no proof: "heuristic".
    for method, status in (("greedy", "heuristic"), ("mip", "optimal")):
        plan, summary = evaluation.pipeline(con, DECISION, P, method)
        assert plan.status == status
        assert set(zip(plan.moves.receiver, plan.moves.option_id)) == {("SC", "OPT2")}
        assert summary["net_gain_try"] == pytest.approx(100.0)
        assert summary["status"] == status


def test_pipeline_passes_value_to_weighting(con):
    # value="margin": the OPT2→SC score 280 < 500 route fixed cost → the MIP moves nothing.
    plan, summary = evaluation.pipeline(con, DECISION, P, "mip", value="margin")
    assert len(plan.moves) == 0
    assert plan.objective == pytest.approx(0.0)


def _counting(monkeypatch, method="mip"):
    """Replaces SOLVERS[method] with a wrapper that counts calls."""
    counter = {"n": 0}
    original = evaluation.SOLVERS[method]

    def counted(*args, **kwargs):
        counter["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setitem(evaluation.SOLVERS, method, counted)
    return counter


def test_cache_second_call_does_not_call_solver(con, tmp_path, monkeypatch):
    counter = _counting(monkeypatch)
    plan1, summary1 = evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path)
    plan2, summary2 = evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path)
    assert counter["n"] == 1
    assert len(list(tmp_path.glob("*.parquet"))) == 1
    assert len(list(tmp_path.glob("*.json"))) == 1
    pd.testing.assert_frame_equal(plan1.moves, plan2.moves)
    assert (plan1.status, plan1.objective, plan1.counters) == (plan2.status, plan2.objective, plan2.counters)
    assert plan2.seconds == pytest.approx(plan1.seconds)   # the solve time, not the read time
    assert summary1 == summary2


def test_cache_keeps_empty_plan_too(con, tmp_path, monkeypatch):
    counter = _counting(monkeypatch)
    for _ in range(2):
        plan, _summary = evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path, value="margin")
        assert len(plan.moves) == 0
    assert counter["n"] == 1


def test_cache_key_sensitive_to_parameters(con, tmp_path, monkeypatch):
    counter = _counting(monkeypatch)
    evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path)
    evaluation.pipeline(con, DECISION, replace(P, route_fixed_cost_try=100.0), "mip", cache=tmp_path)
    evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path, value="margin")
    assert counter["n"] == 3
    assert len(list(tmp_path.glob("*.parquet"))) == 3
    # the method and the decision date are in the key too
    g = _counting(monkeypatch, "greedy")
    evaluation.pipeline(con, DECISION, P, "greedy", cache=tmp_path)
    evaluation.pipeline(con, date(2025, 12, 22), P, "greedy", cache=tmp_path)
    assert g["n"] == 2
    assert len(list(tmp_path.glob("*.parquet"))) == 5


def test_cache_key_sensitive_to_data_file(tmp_path):
    # The key holds the v4 file's path + size + mtime: if the file is renewed, the old
    # plan is not read.
    path = tmp_path / "v4.duckdb"
    c = duckdb.connect(str(path))
    c.execute("create table t as select 1 as a")
    k1 = evaluation.cache_key(c, DECISION, P, "mip", "revenue")
    assert k1 == evaluation.cache_key(c, DECISION, P, "mip", "revenue")
    c.execute("insert into t select range from range(100000)")
    c.execute("checkpoint")
    k2 = evaluation.cache_key(c, DECISION, P, "mip", "revenue")
    c.close()
    assert k1 != k2


def test_cache_does_not_keep_error_plan(con, tmp_path, monkeypatch):
    # "error" (no integer solution) is not a lasting result: the next call solves again.
    from block_transfer.solvers.plan import empty_moves
    counter = {"n": 0}

    def failing(*args, **kwargs):
        counter["n"] += 1
        return Plan(empty_moves(), "error", 0.0)

    monkeypatch.setitem(evaluation.SOLVERS, "mip", failing)
    for _ in range(2):
        plan, _summary = evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path)
        assert plan.status == "error"
    assert counter["n"] == 2
    assert list(tmp_path.glob("*")) == []


def test_cache_key_sensitive_to_code_digest(con, monkeypatch):
    # If the formulation, the weighting or the candidate code changes, the old plan must not be read.
    k1 = evaluation.cache_key(con, DECISION, P, "mip", "revenue")
    monkeypatch.setattr(evaluation, "code_digest", lambda: "other-code")
    assert evaluation.cache_key(con, DECISION, P, "mip", "revenue") != k1


def test_code_digest_counts_only_solver_sources(tmp_path):
    # Entering the solver: core/**, solvers/**, evaluation.py, ordering.py. Measurement,
    # story selection, preparation and notes must not invalidate the MIP cache.
    (tmp_path / "core").mkdir()
    (tmp_path / "solvers" / "inner").mkdir(parents=True)
    (tmp_path / "core" / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "solvers" / "inner" / "b.py").write_bytes(b"y = 2\n")
    (tmp_path / "evaluation.py").write_bytes(b"z = 3\n")
    (tmp_path / "ordering.py").write_bytes(b"q = 4\n")
    (tmp_path / "measure.py").write_bytes(b"o = 1\n")
    (tmp_path / "story.py").write_bytes(b"h = 1\n")
    (tmp_path / "core" / "notes.txt").write_bytes(b"not counted")
    d1 = evaluation.code_digest(tmp_path)
    (tmp_path / "measure.py").write_bytes(b"o = 2\n")                   # outside the solver
    (tmp_path / "story.py").write_bytes(b"h = 2\n")
    (tmp_path / "prep.py").write_bytes(b"new file\n")
    (tmp_path / "core" / "notes.txt").write_bytes(b"changed")           # not .py
    (tmp_path / "core" / "a.py").write_bytes(b"x = 1\r\n")              # line ending only
    assert evaluation.code_digest(tmp_path) == d1
    for path, content in [("core/a.py", b"x = 9\n"), ("solvers/inner/b.py", b"y = 9\n"),
                          ("evaluation.py", b"z = 9\n"), ("ordering.py", b"q = 9\n")]:
        old = (tmp_path / path).read_bytes()
        (tmp_path / path).write_bytes(content)
        assert evaluation.code_digest(tmp_path) != d1, path
        (tmp_path / path).write_bytes(old)
    assert evaluation.code_digest(tmp_path) == d1
    assert evaluation.code_digest() == evaluation.code_digest()   # the package itself, stable


def test_code_digest_counts_shared_sources(tmp_path):
    # Ruling R6: the shared `source.py` (assortment cells, clean sales) enters the
    # candidates, and `order.py` sets their order; if either changes, the plan cache
    # must be invalidated. The default `extra` really are those files.
    assert [y.name for y in evaluation.SHARED_SOURCES] == ["source.py", "order.py"]
    assert all(y.exists() for y in evaluation.SHARED_SOURCES)
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "a.py").write_bytes(b"x = 1\n")
    shared = tmp_path / "outside" / "source.py"
    shared.parent.mkdir()
    shared.write_bytes(b"k = 1\n")
    d1 = evaluation.code_digest(tmp_path, extra=(shared,))
    assert d1 != evaluation.code_digest(tmp_path, extra=())
    shared.write_bytes(b"k = 1\r\n")                                   # line ending only
    assert evaluation.code_digest(tmp_path, extra=(shared,)) == d1
    shared.write_bytes(b"k = 2\n")
    assert evaluation.code_digest(tmp_path, extra=(shared,)) != d1


def test_summary_gap_pct():
    plan = replace(sample_plan(), objective=1000.0, bound=1012.345)
    assert evaluation.summarise(plan, P)["gap_pct"] == 1.23
    assert evaluation.summarise(sample_plan(), P)["gap_pct"] is None     # greedy / unknown
    assert evaluation.summarise(replace(sample_plan(), objective=0.0, bound=5.0), P)["gap_pct"] is None


def test_cache_keeps_bound(con, tmp_path):
    p1, _ = evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path)
    p2, s2 = evaluation.pipeline(con, DECISION, P, "mip", cache=tmp_path)
    assert p1.bound is not None
    assert p2.bound == p1.bound
    assert s2["gap_pct"] is not None
