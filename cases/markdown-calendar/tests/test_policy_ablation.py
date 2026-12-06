"""`markdown_calendar.policy_ablation` (Ruling R24): the rule's decomposition arms. `RuleCalendar` changes only
the window (the markdown day), `RuleNoDc` only the stock (shelf + in transit); both carry their own code
digest in `parameters()`, and the case's simulation code digest does not depend on this module. The toy is
`test_policy`'s.

Ported from the Turkish `tests/test_politika_ablasyon.py`: the same tests and numbers."""

import pytest
from test_policy import EXIT_SS, MD_SS, TEST, WIN, _base, _rule_v, _run, _world

from markdown_calendar import policy, policy_ablation, simulation


def test_rule_calendar_window():
    """The window is the markdown day: in the free window (05-05) the rule goes deeper while the calendar arm
    keeps rate 0 and takes its first decision on the markdown day; no floor (mode no_early)."""
    w = _world()
    k = policy_ablation.RuleCalendar(_base, TEST, alpha=0.1)
    assert k.window == "calendar" and k.floor == 0.0
    assert k(_rule_v(w, WIN[0]))[0, 0] == 0.0
    assert policy.Rule(_base, TEST, alpha=0.1)(_rule_v(w, WIN[0]))[0, 0] == 0.2
    k = policy_ablation.RuleCalendar(_base, TEST, alpha=0.1)
    assert k(_rule_v(w, MD_SS))[0, 0] == 0.2
    assert set(k.log_table()["day"]) == {MD_SS}
    p = k.parameters()
    assert (p["arm"], p["window"], p["floor"], p["alpha"]) == ("rule_calendar", "calendar", 0.0, 0.1)
    # without a decision (the rate stays) every day outside the window is 0
    k = policy_ablation.RuleCalendar(_base, TEST, alpha=100.0)
    for d, y in _run(k, w, range(WIN[0], MD_SS)).items():
        assert y[0, 0] == 0.0 and y[0, 2] == 0.0, d


def test_rule_no_dc_stock():
    """The stock only shelf + in transit (10 + 5 + 10 = 25): the DC (300) and the open order (100) do not count.
    The rule goes deeper at 0.9 (coverage 425 ÷ 4 ÷ days left = 0.949), the arm without the DC does not
    (25 ÷ 4 ÷ days left is small)."""
    w = _world()
    d = WIN[0]
    assert policy.Rule(_base, TEST, alpha=0.9)(_rule_v(w, d))[0, 0] == 0.2
    k = policy_ablation.RuleNoDc(_base, TEST, alpha=0.9)
    assert k(_rule_v(w, d))[0, 0] == 0.0
    row = k.log_table().iloc[0]
    left = EXIT_SS - d
    assert row["sellable"] == 25 and row["forecast_sales"] == pytest.approx(min(25, 4.0 * left))
    # with the same stock (no DC and no order) the two arms take the same decision
    for alpha in (0.01, 0.1):
        g1, g2 = _rule_v(w, d, dc=0, order=0), _rule_v(w, d, dc=0, order=0)
        assert policy_ablation.RuleNoDc(_base, TEST, alpha)(g1)[0, 0] == \
            policy.Rule(_base, TEST, alpha)(g2)[0, 0]
    p = k.parameters()
    assert (p["arm"], p["window"], p["stock"]) == ("rule_no_dc", "free", "shelf_in_transit")


def test_code_digest_in_the_key_case_digest_independent(tmp_path):
    """The arms' `code` is the content digest of this module and of policy/model/forecast: it changes when a
    file changes; the case's simulation code digest (the running grid's key) does not depend on this module."""
    for cls in policy_ablation.ARMS.values():
        assert cls(_base, TEST, 1.0).parameters()["code"] == policy_ablation.code_digest()
    copy = tmp_path / "markdown_calendar"
    copy.mkdir()
    for y in simulation.PACKAGE_ROOT.glob("*.py"):
        (copy / y.name).write_bytes(y.read_bytes())
    before, case = policy_ablation.code_digest(copy), simulation.case_code_digest(copy)
    assert before == policy_ablation.code_digest() and case == simulation.case_code_digest()
    for name in policy_ablation.CODE_FILES:
        y = copy / name
        old = y.read_bytes()
        y.write_bytes(old + b"\n# changed\n")
        assert policy_ablation.code_digest(copy) != before, name
        if name == "policy_ablation.py":
            assert simulation.case_code_digest(copy) == case
        y.write_bytes(old)
    assert policy_ablation.code_digest(copy) == before
