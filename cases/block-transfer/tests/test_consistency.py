"""Consistency with the real dataset (all marked `data`: they need the real v4 and the cache).

The broken-pair count is not fixed; it is read from the report: `output/report.txt` is
the articles' single source of numbers (spec §6), and this test checks it has not
drifted from the code.
"""
from pathlib import Path

import pytest

from block_transfer import evaluation
from block_transfer.core import candidates as candidates_mod
from block_transfer.core import data, metrics
from block_transfer.core.parameters import Parameters

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "output" / "report.txt"
CACHE = ROOT / "output" / "plans"
BROKEN_LINE = "broken (store, option) pairs: "

# tests/ → block-transfer/ → cases/ → repository root. The fourth article of the series
# (the Turkish article: sql-ve-greedy.mdx); the test skips if it is missing.
ARTICLE = (
    Path(__file__).resolve().parents[3]
    / "site"
    / "src"
    / "content"
    / "article"
    / "transfer"
    / "block-transfer"
    / "sql-and-greedy.mdx"
)


def _broken_in_report() -> int:
    if not REPORT.exists():
        pytest.skip(f"{REPORT} missing; first: cd cases/block-transfer && "
                    "..\\..\\.venv\\Scripts\\python report.py > output\\report.txt")
    for line in REPORT.read_text(encoding="utf-8").splitlines():
        if line.startswith(BROKEN_LINE):
            return int(line[len(BROKEN_LINE):].split()[0].replace(",", ""))
    raise AssertionError(f"{REPORT.name}: no '{BROKEN_LINE}' line")


@pytest.mark.data
def test_broken_pair_count_matches_the_report():
    con = data.connect()
    decision = data.decision_date(con)
    data.views(con, decision)
    assert len(metrics.broken(con, decision)) == _broken_in_report()


@pytest.mark.data
def test_report_passed_conservation():
    """If conservation fails report.py writes nothing to stdout; the report in the file
    is complete and checked."""
    _broken_in_report()                                    # skips naming the command without report.txt
    lines = REPORT.read_text(encoding="utf-8").splitlines()
    assert "=== CONSERVATION ===" in lines
    last = lines[lines.index("=== CONSERVATION ===") + 1]
    assert last.strip().split()[1:3] == ["checks", "held"], last


def _published_sql() -> str:
    """The inside of the ```sql fence in the fourth article.

    No regex: fence lines are matched exactly; if no block or several blocks are
    found the test fails saying what happened instead of passing silently.
    """
    if not ARTICLE.exists():
        pytest.skip(f"the English article is not ported yet: {ARTICLE}")
    lines = ARTICLE.read_text(encoding="utf-8").splitlines()
    blocks: list[str] = []
    inside: list[str] | None = None
    for line in lines:
        if inside is None:
            if line.strip() == "```sql":
                inside = []
        elif line.strip() == "```":
            blocks.append("\n".join(inside))
            inside = None
        else:
            inside.append(line)
    if inside is not None:
        raise AssertionError(f"{ARTICLE.name}: ```sql fence not closed")
    if len(blocks) != 1:
        raise AssertionError(
            f"{ARTICLE.name}: expected exactly one ```sql block, found {len(blocks)}"
        )
    return blocks[0]


@pytest.mark.data
def test_the_articles_sql_gives_the_same_candidates_as_the_python_pipeline():
    """The fourth article's load-bearing claim: the published query gives exactly the
    same candidate list as the Python side. This is exactly where an error showed
    before — when the `cooling` CTE was defined but not used in the donor filter, the
    query returned 1,460 candidates instead of 375.

    The query's only input is `$decision` (no date in the article); the decision date
    comes from `data.decision_date` here."""
    sql = _published_sql()
    con = data.connect()
    decision = data.decision_date(con)
    data.views(con, decision)
    sql_candidates = con.execute(sql, {"decision": decision}).df()
    python_candidates = candidates_mod.generate(con, decision, Parameters())

    assert len(sql_candidates) == len(python_candidates)
    assert set(zip(sql_candidates.donor, sql_candidates.receiver, sql_candidates.option_id)) == set(
        zip(python_candidates.donor, python_candidates.receiver, python_candidates.option_id)
    )


@pytest.mark.data
def test_real_data_mip_cannot_be_worse_than_greedy():
    """The reference scenario (from the cache): if the MIP is 'optimal' its objective
    cannot be below greedy's net gain. With 'limit' there is no guarantee; the report
    checks it separately."""
    con = data.connect()
    decision = data.decision_date(con)
    p = Parameters()
    # From the cache only: a test must not solve the MIP itself (a minute of CBC, and a
    # plan solved by a test would put a time measured under test load into the cache).
    data.views(con, decision)
    key = evaluation.cache_key(con, decision, p, "mip", "revenue")
    if not (CACHE / f"{key}.json").exists():
        pytest.skip("the reference MIP plan is not cached yet (run scenarios.py first)")
    g_plan, g_summary = evaluation.pipeline(con, decision, p, "greedy", cache=CACHE)
    m_plan, m_summary = evaluation.pipeline(con, decision, p, "mip", cache=CACHE)
    assert len(g_plan.moves) > 0, "no move at all in the reference scenario is suspicious"
    if m_plan.status == "optimal":
        assert m_summary["net_gain_try"] >= g_summary["net_gain_try"] - 1e-6
