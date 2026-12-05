"""report.py and scenarios.py: the English format and the gap rule (one rounding), the headline questions
(`QUESTION n · …` a single line, in the right section), old or missing inputs (every rule on its own: stdout
empty, the message on stderr, exit 1; `--draft` exit 2), the demo file equal to `scenarios.build()` and to the
report's numbers, no year printed. No real data (`tests/fake_report`); the end-to-end run by hand
(`report.py > output/report.txt`).

Ported from the Turkish `tests/test_rapor.py`: the same checks, English labels and number format. The fake report
itself is compared with the Turkish one line by line (`tests/parity/tr_fake_report.py`,
`tests/parity/en_fake_report.py`, `tests/parity/lines.py`)."""

import copy
import json
import re

import pandas as pd
import pytest

import fake_report
import report
import scenarios

PREPARE = report.prepare


def _text(tmp_path, g=None, **extra) -> str:
    v = report.prepare(**fake_report.write(tmp_path, g), **extra)
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0, text
    return text


def _section(text: str, name: str) -> str:
    start = text.index(f"=== {name} ===")
    end = text.find("\n=== ", start + 1)
    return text[start:] if end < 0 else text[start:end]


def _main(tmp_path, monkeypatch, g=None, argv=(), **write_extra) -> int:
    k = fake_report.write(tmp_path, g, **write_extra)
    monkeypatch.setattr(report, "prepare", lambda small=False, draft=False: PREPARE(**k, draft=draft))
    return report.main(list(argv))


# --------------------------------------------------------------------------- format and the gap rule


def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89" and report.s(824165) == "824,165"
    assert report.s(-3.2, 1) == "−3.2" and report.s(-0.0004, 3) == "0.000" and report.s(None) == "—"
    assert report.pct(68.97698) == "68.98%" and report.pct_of(0.1234) == "12.3%" and report.pct(-4.56, 1) == "−4.6%"
    assert report.signed(1.234, 2) == "+1.23" and report.signed(-0.001, 2) == "0.00"
    assert report.money(530_000) == "+0.53 TRY m (+0.5)" and report.money(-1_049_999) == "−1.05 TRY m (−1.1)"
    assert report.percent(0.45675) == "45.68% (45.7%)"
    assert report.wk(0) == "0" and report.wk(-3) == "−3" and report.wk(2) == "+2"


def test_gap_rule(tmp_path):
    """Every one-decimal gap is the two-decimal gap rounded half up once (not the gap of the one-decimal levels);
    the demo and the report round by the same rule; every `x.xx (y.y)` pair the report prints keeps this rule."""
    for x2, x1 in ((0.95, 1.0), (-0.35, -0.4), (0.25, 0.3), (1.45, 1.5), (0.02, 0.0), (-0.05, -0.1)):
        assert report.one_decimal(x2) == pytest.approx(x1)
    a, c = 40.04, 40.15                                   # two decimals: +0.11 → +0.1; one-decimal levels 40.0 / 40.2
    assert report.diff(a, c, 2) == pytest.approx(0.11) and report.diff1(a, c) == pytest.approx(0.1)
    assert report.diff(a, c, 1) == pytest.approx(0.2)
    assert report.money_gap(1_004_900, 1_149_900) == "+0.15 TRY m (+0.2)"    # levels 1.00 / 1.15: +0.15 → +0.2
    for x in (10.045, 94.2449, 37.205, 0.65, 4.2449, -0.049):
        assert scenarios.round1(x) == report.one_decimal(report.rnd(x, 2))
    m = _text(tmp_path)
    found = re.findall(r"([+−]?\d+\.\d\d) TRY m \(([+−]?\d+\.\d)\)", m)
    assert len(found) > 100
    for two, one in found:
        x2 = float(two.replace("−", "-"))
        assert report.s(report.one_decimal(x2), 1) == one.lstrip("+")
    percentages = re.findall(r"−?(\d+\.\d\d)% \(−?(\d+\.\d)%\)", m)
    assert len(percentages) > 20
    for two, one in percentages:
        assert report.s(report.one_decimal(float(two)), 1) == one
    # the analysis sections: every percentage two decimals + one decimal in brackets; no one-decimal percentage alone
    pair = re.compile(r"−?[\d,]+\.\d\d% \(−?[\d,]+\.\d%\)")
    for name in ("DATA", "BROKEN SIZES", "SLOW STOCK", "ELIGIBILITY"):
        b_ = _section(m, name)
        assert pair.search(b_), name
        assert not re.search(r"\d\.\d%", pair.sub("", b_)), name
    # the previous-season gap: the levels two decimals, the gap the gap of the two-decimal levels and that rounded once
    line = next(x for x in _section(m, "BROKEN SIZES").splitlines() if "AW24 − AW23" in x)
    d = re.search(r"net ([\d.]+)% \([\d.]+%\) − ([\d.]+)% \([\d.]+%\) = ([+−]?\d+\.\d\d) pts \(([+−]?\d+\.\d)\)", line)
    number = [float(x.replace("−", "-")) for x in d.groups()]
    assert number[2] == pytest.approx(round(number[0] - number[1], 2)) and report.s(
        report.one_decimal(number[2]), 1) == d.group(4).lstrip("+")
    assert report.point_gap(0.40044, 0.40154) == "+0.11 pts (+0.1)"      # not the one-decimal levels 40.0% / 40.2%
    # DECOMPOSITION: the opt − opt_set gap from the printed two-decimal levels
    g = fake_report.inputs()["game"]["runs"]
    a_, b_ = (g[f"{k}_AW24"]["measurement"]["money"]["net"]["medium"] for k in ("opt_set", "opt"))
    assert f"opt − opt_set: net (medium) {report.money_gap(a_, b_)}" in _section(m, "DECOMPOSITION")


def test_question_lines_single(tmp_path):
    """Q1–Q8 each exactly once, a single line, in the right section; the sections in order."""
    m = _text(tmp_path)
    order = [m.index(f"=== {name} ===") for name, _ in report.SECTIONS]
    assert order == sorted(order)
    assert [name for name, _ in report.SECTIONS][:13] == [
        "DATA", "BROKEN SIZES", "SLOW STOCK", "ELIGIBILITY", "PLAN", "PATH 0", "PATHS", "DECOMPOSITION",
        "SELL-THROUGH", "MONEY", "FORECAST", "SIDE EFFECTS", "STORY"]
    place = {1: "SELL-THROUGH", 2: "MONEY", 3: "DECOMPOSITION", 4: "DECOMPOSITION", 5: "SELL-THROUGH",
             6: "SELL-THROUGH", 7: "DECOMPOSITION", 8: "STORY"}
    for n, section in place.items():
        assert m.count(f"QUESTION {n} · ") == 1 and f"QUESTION {n} · " in _section(m, section)
        line = next(x for x in m.splitlines() if x.startswith(f"QUESTION {n} · "))
        assert len(line) > 60
    assert not re.search(r"QUESTION (9|\d\d) ", m)
    assert "checks held" in _section(m, "CONSERVATION") and "DRAFT" not in m


def test_report_prints_no_year_and_is_byte_for_byte_the_same(tmp_path):
    g = fake_report.inputs()
    assert "2024-12-09" in json.dumps(g["story"]) and "2023-01-01" in json.dumps(g["analysis"])
    m = _text(tmp_path / "a", g)
    assert report.years(m) == [] and _text(tmp_path / "b", g) == m


def test_demo_equals_build(tmp_path, capsys):
    """The demo file is equal to `scenarios.build()`: 27 combinations, the Demo format (parameters, twins,
    results[key] {summary, rows}); the cards equal the report's numbers (the DEMO section checks). If a card in
    the file differs the report falls with conservation (stdout empty, exit 1)."""
    o = fake_report.inputs()["game"]
    d = scenarios.build(o)
    assert d == scenarios.build(copy.deepcopy(o)) and set(d) == {"version", "parameters", "twins", "results"}
    assert [p["name"] for p in d["parameters"]] == ["arm", "cost_package", "season"]
    labels = {p["name"]: p["value_labels"] for p in d["parameters"]}
    assert labels["arm"] == {"rule": "the expert's rule", "opt_set": "optimisation, sets completed",
                             "opt": "optimisation, free"}
    assert labels["cost_package"]["low"] == "low cost" and list(labels["season"]) == ["winter", "summer", "total"]
    assert len(d["results"]) == 27 and all(set(r) == {"summary", "rows"} for r in d["results"].values())
    r = d["results"]["opt|high|total"]
    assert list(r["summary"]) == list(scenarios.CARDS) and r["rows"] == [{"run": "opt_AW24"}, {"run": "opt_SS25"}]
    net = sum(o["runs"][f"opt_{z}"]["measurement"]["money"]["net"]["high"] for z in ("AW24", "SS25"))
    assert r["summary"]["net_gap_mtry"] == report.one_decimal(report.rnd(net / 1e6, 2))
    assert all(isinstance(x, (int, float)) for r in d["results"].values() for x in r["summary"].values())
    assert json.loads(scenarios.text(d)) == d
    m = _text(tmp_path / "a")
    de = _section(m, "DEMO")
    assert "27 combinations" in de and f"version {d['version']}" in de
    k = fake_report.write(tmp_path / "b")
    broken = scenarios.build(o)
    broken["results"]["rule|medium|winter"]["summary"]["broken_size_gap"] += 1
    scenarios.write(broken, k["demo_path"])
    v = report.prepare(**k)
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "DEMO" in capsys.readouterr().err


# --------------------------------------------------------------------------- old or missing input


def _rejected(tmp_path, monkeypatch, capsys, g=None, message="", **write_extra):
    """`Missing` in the strict mode: stdout empty, the message on stderr, exit 1; in a draft the section is skipped,
    exit 2."""
    assert _main(tmp_path, monkeypatch, g, **write_extra) == 1
    y = capsys.readouterr()
    assert y.out == "" and re.search(message, y.err), y.err
    assert _main(tmp_path, monkeypatch, g, argv=["--draft"], **write_extra) == 2
    out = capsys.readouterr().out
    assert "DRAFT" in out and "=== CONSERVATION ===" in out and report.years(out) == []
    return out


def test_old_input_rejected(tmp_path, monkeypatch, capsys):
    """No game.json: `Missing` in both modes (exit 1); every input fresh: exit 0."""
    assert _main(tmp_path / "full", monkeypatch) == 0
    assert capsys.readouterr().out.startswith("Broken-size transfer")
    monkeypatch.undo()
    k = fake_report.write(tmp_path / "none")
    (k["output"] / "game.json").unlink()
    with pytest.raises(report.Missing, match="game.json"):
        report.prepare(**k, draft=True)


def test_grid_run_missing(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    del g["game"]["runs"]["p3_opt_SS25"]
    out = _rejected(tmp_path, monkeypatch, capsys, g, "no p3_opt_SS25")
    assert "[missing:" in out


def test_lumoda_run_missing(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    g["game"]["lumoda"]["2"] = {"name": "p2_lumoda", "valid": False, "skipped": "Lumoda run not in the cache"}
    _rejected(tmp_path, monkeypatch, capsys, g, "p2_lumoda")


def test_invalid_run(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    r = g["game"]["runs"]["rule_28_SS25"]
    r.update(valid=False, measurement=None)
    r["conservation"]["plan_not_cut"] = False
    _rejected(tmp_path, monkeypatch, capsys, g, "rule_28_SS25 invalid")


def test_measured_with_another_measurement_digest(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    g["game"]["runs"]["oracle_AW24"]["measure_digest"] = "old_" * 16
    _rejected(tmp_path, monkeypatch, capsys, g, "oracle_AW24 not measured with today's measurement code")


def test_measured_with_another_lumoda(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    g["game"]["runs"]["p1_rule_AW24"]["lumoda_key"] = g["game"]["lumoda"]["0"]["key"]
    _rejected(tmp_path, monkeypatch, capsys, g, "p1_rule_AW24 not measured with its path's Lumoda")


def test_cached_run_with_old_code(tmp_path, monkeypatch, capsys):
    """The run's cache folder is missing or its `meta.json` is not with today's case code."""
    e = fake_report.inputs()["game"]["runs"]["opt_set_AW24"]
    _rejected(tmp_path / "a", monkeypatch, capsys, message="opt_set_AW24 .*case code",
              metas={"opt_set_AW24": {**fake_report.IDENTITY, "key": e["key"], "case": "old"}})
    _rejected(tmp_path / "b", monkeypatch, capsys, message="opt_SS25 run .* is missing",
              metas={"opt_SS25": {"key": "other"}})


def test_plan_not_with_todays_decision_code(tmp_path, monkeypatch, capsys):
    r = fake_report.inputs()["game"]["runs"]["p4_oracle_SS25"]
    _rejected(tmp_path, monkeypatch, capsys, message="p4_oracle_SS25 plan .*decision code",
              plans={"p4_oracle_SS25": fake_report.plan_json(r, "old_" * 16)})


def test_old_plan_with_the_same_identity_does_not_mislead(tmp_path):
    """A plan with the same moves may stand in the cache with an old decision code too (same identity, another
    key; even if it comes first by name): with a file built with today's code it does not count as old; with the
    old file only it does."""
    k = fake_report.write(tmp_path)
    r = fake_report.inputs()["game"]["runs"]["rule_AW24"]
    current = next(k["plans"].glob("rule_AW24_p0_*.json"))
    old = json.dumps(fake_report.plan_json(r, "old_" * 16), ensure_ascii=False)
    (k["plans"] / "rule_AW24_p0_00000000000000000000.json").write_text(old, encoding="utf-8")
    assert "rule_AW24" in report.prepare(**k).valid
    current.unlink()
    with pytest.raises(report.Missing, match="rule_AW24 plan was not built with today's decision code"):
        report.prepare(**k)


def test_forecast_accuracy_old(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    g["game"]["forecast"]["0"]["SS25"]["plan_identity"] = "other"
    _rejected(tmp_path / "a", monkeypatch, capsys, g, "forecast accuracy for path 0 SS25")
    g = fake_report.inputs()
    del g["game"]["forecast"]["3"]
    _rejected(tmp_path / "b", monkeypatch, capsys, g, "forecast accuracy for path 3")


def test_analysis_old(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    g["analysis"]["code"] = "old"
    _rejected(tmp_path / "a", monkeypatch, capsys, g, "analysis.json not written with today's code")
    g = fake_report.inputs()
    g["analysis"]["data"] = ["lumoda-v4.duckdb", 1, 2]
    _rejected(tmp_path / "b", monkeypatch, capsys, g, "analysis.json not from today's v4")
    g = fake_report.inputs()
    g["analysis"] = None
    _rejected(tmp_path / "c", monkeypatch, capsys, g, "no analysis.json")


def test_story_old(tmp_path, monkeypatch, capsys):
    g = fake_report.inputs()
    g["story"]["code"] = "old"
    _rejected(tmp_path / "a", monkeypatch, capsys, g, "story.json not written with today's code")
    g = fake_report.inputs()
    g["story"]["run"]["key"] = "other"
    _rejected(tmp_path / "b", monkeypatch, capsys, g, "story.json not from this game.json")


def test_demo_file_missing(tmp_path, monkeypatch, capsys):
    _rejected(tmp_path, monkeypatch, capsys, message="no broken-size-transfer.json", demo=False)


def test_conservation_broken_empty(tmp_path, capsys):
    """If the report's internal consistency (the rule plan's completed receivers = the measured receiver pairs,
    the analysis funnel = the reference snapshot, the story scene = the first candidate, the published decision
    morning = path 0 Lumoda's decision snapshot) breaks: stdout empty, exit 1."""
    for brk in (lambda g: g["game"]["runs"]["rule_AW24"]["measurement"]["plan"].__setitem__("receiver_pairs", 1),
                lambda g: g["analysis"]["funnel"]["SS25"]["steps"][1].__setitem__("pairs", 1),
                lambda g: g["story"]["scene"].__setitem__("received", 99),
                lambda g: g["analysis"]["funnel"]["AW24"]["summary"].__setitem__("broken_sizes", 1)):
        g = fake_report.inputs()
        brk(g)
        v = report.prepare(**fake_report.write(tmp_path, g))
        assert report.buffered(lambda: report.body(v)) == (1, "")
        y = capsys.readouterr()
        assert y.out == "" and "conservation broken" in y.err


# --------------------------------------------------------------------------- conditional claims


def test_expectations_from_the_computed_value(tmp_path):
    """The causal expectations' (K13) line depends on the computed value: DOES NOT HOLD when it does not."""
    m = _text(tmp_path / "a")
    assert "the set condition lowers the gain and shrinks broken sizes more: DOES NOT HOLD" in _section(m, "DECOMPOSITION")
    assert "the rule, which ignores cost, turns negative in the high package: HOLDS" in _section(m, "MONEY")
    g = fake_report.inputs()
    for z in ("AW24", "SS25"):
        for k in g["game"]["runs"][f"opt_set_{z}"]["measurement"]["broken_sizes"].values():
            k["scopes"]["all"]["difference"]["broken_sizes"] -= 1_000
            k["scopes"]["all"]["decomposition"]["common"] -= 1_000
    m2 = _text(tmp_path / "b", g)
    assert "the set condition lowers the gain and shrinks broken sizes more: HOLDS" in _section(m2, "DECOMPOSITION")


def test_run_without_gap_prints_none(tmp_path):
    """If the plan's gap was not measured (None) the report prints "—", not "0.00%", and says in how many runs."""
    r = fake_report.inputs()["game"]["runs"]["opt_SS25"]
    pj = fake_report.plan_json(r, fake_report.DECISION_CODES["opt"])
    pj["info"]["gap"] = None
    v = report.prepare(**fake_report.write(tmp_path, plans={"opt_SS25": pj}))
    code, m = report.buffered(lambda: report.body(v))
    assert code == 0
    p = _section(m, "PLAN")
    assert "opt SS25: status optimal, source narrowed, gap —" in p and "opt — (no gap: 1 runs)" in p
    assert "opt_set 1.70% (1.7%)" in p


def test_derived_rates_equal_the_measured(tmp_path, capsys):
    """The sell-through rates derived again as Σ numerator ÷ Σ denominator (for the two-season total) must equal,
    in a single season, the field `metrics` measured (CONSERVATION); otherwise stdout empty, exit 1."""
    for field in ("field_to_markdown", "field_to_exit", "effect_rate"):
        g = fake_report.inputs()
        g["game"]["runs"]["p2_opt_set_SS25"]["measurement"]["sell_through"][field] += 1e-6
        v = report.prepare(**fake_report.write(tmp_path / field, g))
        assert report.buffered(lambda: report.body(v)) == (1, "")
        assert "p2_opt_set_SS25: the sell-through rates derived again" in capsys.readouterr().err


# --------------------------------------------------------------------------- Task 14 extra measures (R37, R38)


def test_plan_overlap_toy():
    """The unit-weighted common share per plan: a 4 units, b 5 units. Receiver cell (A, U1): a 3, b 2; (A, U2): a 1,
    b 1; (B, U1): b only 2. Common 2 + 1 = 3 → 3/4 of a, 3/5 of b. Move and route separate keys; an empty plan
    None."""
    k = ["option_id", "product_id", "size_order", "donor", "receiver", "units"]
    a = pd.DataFrame([("O", "U1", 1, "V1", "A", 3), ("O", "U2", 2, "V2", "A", 1)], columns=k)
    b = pd.DataFrame([("O", "U1", 1, "V2", "A", 2), ("O", "U2", 2, "V2", "A", 1), ("O", "U1", 1, "V1", "B", 2)],
                     columns=k)
    o = report.plan_overlap(a, b)
    assert (o["receiver_cell"]["common_units"] == 3 and o["receiver_cell"]["share_a"] == 0.75
            and o["receiver_cell"]["share_b"] == 0.6)
    # donor cell: (V1, U1) a 3 b 2; (V2, U2) 1, 1; (V2, U1) b only 2 → 3
    assert o["donor_cell"]["common_units"] == 3
    # move: only (V2, A, U2) common → 1
    assert o["move"]["common_units"] == 1 and o["move"]["share_a"] == 0.25 and o["move"]["share_b"] == 0.2
    # route: (V1, A) a only 3; (V2, A) a 1, b 3; (V1, B) b only 2 → common units 1, common routes 1, a 2, b 2
    assert o["route"]["common_units"] == 1 and (
        o["route"]["distinct_common"], o["route"]["distinct_a"], o["route"]["distinct_b"]) == (1, 2, 2)
    empty = report.plan_overlap(a.iloc[:0], b)["route"]
    assert empty["share_a"] is None and empty["common_units"] == 0 and empty["distinct_common"] == 0


def test_report_broken_decomposition_lines(tmp_path):
    """PATH 0: arm × season, two snapshots, two scopes; the three add up to the gap, and the two seasons' `common`
    total. Numbers in English."""
    g = fake_report.inputs()
    m = _text(tmp_path, g)
    y0 = _section(m, "PATH 0")
    o = {z: g["game"]["runs"][f"rule_{z}"]["measurement"]["broken_sizes"]["before_markdown"]["scopes"]["all"]
         for z in ("AW24", "SS25")}
    a = o["AW24"]["decomposition"]
    assert (f"last Monday before the markdown, all stock: gap {report.signed(o['AW24']['difference']['broken_sizes'])} "
            f"= common {report.signed(a['common'])}, sold out in the arm {report.signed(a['sold_out_in_arm'])}") in y0
    assert y0.count("first Monday after arrival, transferred pairs: gap") == 10
    common = o["AW24"]["decomposition"]["common"] + o["SS25"]["decomposition"]["common"]
    assert ("rule · both seasons common (the broken-size gap in the pairs stocked in both worlds): last Monday before "
            f"the markdown, all stock {report.signed(common)}") in y0


def test_report_plan_source_lines(tmp_path):
    """PLAN: units from full sets and their share, full-set donor pairs, touched and emptied cells, single-unit
    routes, arm × season."""
    g = fake_report.inputs()
    p = g["game"]["runs"]["opt_AW24"]["measurement"]["plan"]
    pl = _section(_text(tmp_path, g), "PLAN")
    assert (f"opt AW24 where the goods come from: from full sets {report.s(p['from_full_set_units'])} / "
            f"{report.s(p['units'])} units, {report.percent(p['from_full_set_share'])}; full-set donor pairs "
            f"{report.s(p['full_set_donor_pairs'])} / {report.s(p['donor_pairs'])}") in pl
    assert f"single-unit routes {report.s(p['single_unit_routes'])} / {report.s(p['routes'])}" in pl
    assert pl.count("where the goods come from:") == 10


def test_report_oracle_overlap_from_the_plan_cache(tmp_path):
    """DECOMPOSITION S7: the overlap of the opt and oracle plans from the plan cache (the unit-weighted share and
    the common routes), both seasons."""
    k = fake_report.write(tmp_path)
    v = report.prepare(**k)
    a = v.moves["opt_AW24"], v.moves["oracle_AW24"]
    o = report.plan_overlap(*a)
    code, m = report.buffered(lambda: report.body(v))
    de = _section(m, "DECOMPOSITION")
    assert code == 0 and de.count("plan overlap") == 2
    assert (f"receiver cell {report.percent(o['receiver_cell']['share_a'])} of opt's, "
            f"{report.percent(o['receiver_cell']['share_b'])} of the oracle's") in de
    assert (f"common routes {report.s(o['route']['distinct_common'])} (opt {report.s(o['route']['distinct_a'])}, "
            f"oracle {report.s(o['route']['distinct_b'])})") in de


def test_overlap_plan_rejected_when_its_identity_does_not_match(tmp_path, monkeypatch, capsys):
    """If the moves file the overlap reads does not give the plan's identity or is missing: `Missing`, stdout
    empty, exit 1."""
    k = fake_report.write(tmp_path)
    pq = next(k["plans"].glob("oracle_SS25_p0_*.parquet"))
    pd.read_parquet(pq).assign(units=9).to_parquet(pq, index=False)
    with pytest.raises(report.Missing, match="the moves of the oracle_SS25 plan do not match its identity"):
        report.prepare(**k)
    pq.unlink()
    with pytest.raises(report.Missing, match="the moves file of the oracle_SS25 plan is missing"):
        report.prepare(**k)


def test_report_story_new_measures(tmp_path):
    """STORY: the arrival per donor, "the earliest arrival … the latest arrival", the sale in Lumoda of the size
    given (the price in English), the scene budget and the routes' carriage; net the total of the printed
    levels."""
    h = _section(_text(tmp_path), "STORY")
    assert "the earliest arrival 1 days after the decision, the latest arrival 4 days after the decision" in h
    assert "arrival 4 days after the decision" in h and "arrival 1 days after the decision;" not in h
    assert ("in Lumoda without the transfer L sells 1 units, the first sale 3 days after the decision, 1,629.99 TRY; "
            "M does not sell") in h
    assert ("scene budget (arm − Lumoda, the same cells, decision to exit): receiver +5 units, +8,150 TRY; donors "
            "−5 units, −6,683 TRY; net 0 units, +1,467 TRY") in h
    assert "carriage: 5 routes, low cost 1,500 TRY, medium cost 2,500 TRY" in h


@pytest.mark.parametrize("brk,message", [
    (lambda g: g["game"]["runs"]["rule_AW24"]["measurement"]["broken_sizes"]["before_markdown"]["scopes"]["all"]
     ["decomposition"].__setitem__("common", 1), "rule_AW24: broken-size decomposition"),
    (lambda g: g["game"]["runs"]["opt_SS25"]["measurement"]["plan"].__setitem__("from_full_set_units", 10 ** 6),
     "opt_SS25: where the goods come from"),
    (lambda g: g["story"]["scene"]["budget"]["net"].__setitem__("try", 1.0), "STORY: scene budget"),
    (lambda g: g["story"]["scene"]["donors"][0].__setitem__("arrival_day", 9), "STORY: the earliest and latest arrival"),
    (lambda g: g["story"]["scene"]["carriage"].__setitem__("medium", 1.0), "STORY: carriage"),
], ids=["decomposition", "source", "budget", "arrival", "carriage"])
def test_new_measure_checks(tmp_path, capsys, brk, message):
    g = fake_report.inputs()
    brk(g)
    v = report.prepare(**fake_report.write(tmp_path, g))
    assert report.buffered(lambda: report.body(v)) == (1, "")
    y = capsys.readouterr()
    assert y.out == "" and message in y.err


# --------------------------------------------------------------------------- final wave


def _line(text: str, name: str, containing: str) -> str:
    return next(x for x in _section(text, name).splitlines() if containing in x)


def test_slow_remaining_sizes_separate_and_named(tmp_path):
    """R39: the main line with the sales of all sizes (`broken_slow`); the sales of the stocked sizes are a separate,
    labelled line."""
    g = fake_report.inputs()
    for b in g["analysis"]["season"].values():
        for w in b["weekly"]:
            w["slow"]["broken_slow_remaining"]["broken"]["non_selling"]["n"] = 1_800    # (1800 + 500) / 5300 = 43.40%
    m = _text(tmp_path, g)
    assert m.count("with the remaining sizes' sales only") == 4
    assert "43.40%" in _line(m, "SLOW STOCK", "with the remaining sizes' sales only")
    assert "43.40%" not in _line(m, "SLOW STOCK", "reference Monday")


def test_question5_share_only_if_same_sign(tmp_path):
    """The share of a mixed-sign total means nothing (it exceeds 100%): the share is printed only if the three
    windows have the same sign."""
    assert re.search(r"share \d", _line(_text(tmp_path / "a"), "SELL-THROUGH", "QUESTION 5"))
    g = fake_report.inputs()
    for z in ("AW24", "SS25"):                      # the total stays the same (conservation): the outlet turns negative
        e = g["game"]["runs"][f"rule_{z}"]["measurement"]["sell_through"]["effect_units"]
        e["full_price"], e["outlet"] = e["full_price"] + 100_000, e["outlet"] - 100_000
    s = _line(_text(tmp_path / "b", g), "SELL-THROUGH", "QUESTION 5")
    assert "outlet −" in s and "share" not in s


def test_money_net_with_off_test_revenue(tmp_path):
    """MONEY: the medium package's net + the off-test revenue, one line; so that the article's "had it counted"
    sentence is not the reader's own subtraction."""
    g = fake_report.inputs()
    o = g["game"]["runs"]["rule_AW24"]["measurement"]
    o["money"]["net"]["medium"], o["side_effects"]["off_test_revenue_difference"] = 40_000.0, -50_000.0
    s = _line(_text(tmp_path, g), "MONEY", "rule · AW24 (winter): net ")
    assert "net +0.04 TRY m (0.0), off-test revenue −0.05 TRY m (−0.1), total −0.01 TRY m (0.0)" in s
