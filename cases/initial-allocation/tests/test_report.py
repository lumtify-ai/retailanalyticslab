"""report.py and report_b.py: English format, differences / ratios from the printed values, buffer +
conservation (stdout empty if broken), section headings and their order, the eight headline
questions' lines, draft mode, the cache record check. No real data (a fake `ReportData`); the
end-to-end run by hand (`report.py > output/report.txt`, two runs byte for byte the same).

`fake_report.install` (the autouse fixture) gives `game.EXISTING_KEYS` the fake runs' keys and,
while the Store Clustering port is missing, stands a stub in for `store_clustering`."""

import json
from pathlib import Path

import pandas as pd
import pytest

import report
import report_b
from initial_allocation import calibration, game, ordering
from tests import fake_report

_MAP = Path(__file__).resolve().parents[3] / "glossary" / "library.tsv"


@pytest.fixture(autouse=True)
def _stand_ins(monkeypatch):
    fake_report.install(monkeypatch)


# --------------------------------------------------------------------------- format


def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89"
    assert report.s(824165) == "824,165"
    assert report.s(0.555, 2) == "0.56" and report.s(-3.2, 1) == "−3.2"
    assert report.s(float("nan")) == "—" and report.s(None) == "—"
    assert report.y(0.1234) == "12.3%" and report.y(-0.032) == "−3.2%" and report.y(None) == "—"
    assert report.pct(68.97698) == "69.0%" and report.pct(68.97698, 2) == "68.98%" and report.pct(-4.56) == "−4.6%"
    assert report.signed(1.234, 2) == "+1.23" and report.signed(-0.32, 2) == "−0.32"
    assert report.signed(0.001, 2) == "0.00" and report.signed(19866) == "+19,866"
    assert report.try_(49133131.55) == "TRY 49,133,132"


def test_minus_zero_not_printed():
    assert report.s(-0.004, 2) == "0.00" and report.s(-0.4) == "0" and report.pct(-0.04) == "0.0%"


def test_differences_from_printed_values():
    assert report.diff(100.4, 200.6) == 101
    assert report.diff(68.97698, 71.37184, 2) == pytest.approx(2.39)          # 71.37 − 68.98
    assert report.diff(68.97698, 71.37184, 1) == pytest.approx(2.4)           # 71.4 − 69.0
    for x in (1.005, 2.675, 38904608.50914, 13.47):
        for n in (0, 1, 2):
            assert report.s(report.shown(x, n), n) == report.s(x, n)
    assert report.ratio(13.47, 19.24, 1, 1) == pytest.approx(13.5 / 19.2)
    assert report.ratio(1, 0) is None


def test_one_decimal_is_two_decimals_rounded_once():
    # R53: half away from zero, in decimal arithmetic (binary floating point would take 0.95 to 0.9, 1.45 to 1.4)
    for x2, x1 in ((0.95, 1.0), (-0.35, -0.4), (0.25, 0.3), (2.25, 2.3), (1.45, 1.5), (0.84, 0.8), (-0.18, -0.2),
                   (0.02, 0.0), (-0.03, 0.0)):
        assert report.one_decimal(x2) == pytest.approx(x1)
    assert report.signed(report.one_decimal(-0.03), 1) == "0.0"
    # one quantity: the two-decimal difference +2.25 → +2.3 to one decimal; the difference of one-decimal
    # levels would be 71.2 − 69.0 = 2.2
    assert report.diff(68.98, 71.23, 2) == pytest.approx(2.25)
    assert report.diff1(68.98, 71.23) == pytest.approx(2.3) and report.diff(68.98, 71.23, 1) == pytest.approx(2.2)
    assert report.diff1(76.0, 74.13) == pytest.approx(-1.9)


def test_direction_from_printed_values():
    assert report.direction(71.372, 68.977, True, 1) == "ahead"
    assert report.direction(17.844, 19.771, False, 2) == "ahead"
    assert report.direction(68.981, 68.977, True, 2) == "level"                  # 68.98 = 68.98
    assert report.direction(67.6, 68.977, True, 1) == "behind"


def test_closed_share():
    # (arm − lumoda) ÷ (oracle − lumoda), from the printed values
    assert report.closed_share(70.41, 68.98, 71.23, 2) == pytest.approx((70.41 - 68.98) / (71.23 - 68.98))
    assert report.closed_share(70.0, 68.98, 68.98, 2) is None                  # no gap to close


def test_path_diffs():
    f = report.path_diffs([65.10, 64.07, 64.74], [65.00, 63.23, 64.41], 2)
    assert f["diffs"] == pytest.approx([0.10, 0.84, 0.33])
    assert f["median"] == pytest.approx(0.33) and f["positive"] == 3 and f["negative"] == 0 and f["n"] == 3


# ------------------------------------------------------------- buffer and conservation


def test_buffered_writes_nothing_to_stdout_if_conservation_breaks(capsys):
    def broken():
        print("=== DATA ===")
        report.conservation([("a number does not hold", False)])

    assert report.buffered(broken) == (1, "")
    caught = capsys.readouterr()
    assert caught.out == "" and "a number does not hold" in caught.err
    assert report.buffered(lambda: print("=== DATA ===")) == (0, "=== DATA ===\n")


def test_conservation_counts_and_names_the_failures():
    assert report.conservation([("a", True), ("b", True)]) == 2
    with pytest.raises(AssertionError, match="conservation broken") as e:
        report.conservation([("holds", True), ("Σ group = total", False)])
    assert "Σ group = total" in str(e.value) and "holds" not in str(e.value)
    with pytest.raises(AssertionError, match="no checks at all"):
        report.conservation([])


# ------------------------------------------------------------- sections


def test_section_order_as_the_spec():
    assert [name for name, _ in report.SECTIONS] == [
        "DATA", "RULE", "CALIBRATION", "PATH 0", "PATHS", "CAP", "FIXED SCHEDULE", "HOLD-BACK", "STRATEGY",
        "ACCURACY", "SIZES", "STORY", "DEMO", "CLUSTER", "NARRATIVE ASSUMPTIONS", "CONSERVATION"]


def test_body_prints_headings_in_order_conservation_last(monkeypatch):
    order = []
    fake = [(name, (lambda name: lambda v, ek: (order.append(name), ek.append((name, True))))(name))
            for name, _ in report.SECTIONS]
    monkeypatch.setattr(report, "SECTIONS", fake)
    code, text = report.buffered(lambda: report.body(fake_report.empty_data()))
    assert code == 0
    headings = [x[4:-4] for x in text.splitlines() if x.startswith("=== ")]
    assert headings == [name for name, _ in fake]
    assert order == headings


def test_body_empty_if_conservation_breaks(monkeypatch, capsys):
    fake = [(name, lambda v, ek: ek.append(("broken", False))) for name, _ in report.SECTIONS]
    monkeypatch.setattr(report, "SECTIONS", fake)
    assert report.buffered(lambda: report.body(fake_report.empty_data())) == (1, "")
    assert "broken" in capsys.readouterr().err


def test_final_mode_missing_run_empty_like_conservation(monkeypatch, capsys):
    def missing(v, ek):
        raise report_b.Missing("hold_best_t45")

    monkeypatch.setattr(report, "SECTIONS", [("DATA", missing), ("CONSERVATION", lambda v, ek: ek.append(("x", True)))])
    assert report.buffered(lambda: report.body(fake_report.empty_data())) == (1, "")
    assert "hold_best_t45" in capsys.readouterr().err


def test_draft_mode_prints_the_missing_line_and_goes_on(monkeypatch):
    def missing(v, ek):
        print("  a line printed before")
        raise report_b.Missing("hold_best_t45", "uncertainty")

    monkeypatch.setattr(report, "SECTIONS", [("DATA", missing), ("CONSERVATION", lambda v, ek: ek.append(("x", True)))])
    v = fake_report.empty_data(draft=True, missing=["hold_best_t45: not in game.json"])
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0
    assert "a line printed before" in text and "[missing: hold_best_t45, uncertainty]" in text
    assert "=== CONSERVATION ===" in text and "DRAFT" in text and "hold_best_t45: not in game.json" in text


def test_main_stdout_empty_without_inputs(monkeypatch, capsys):
    def absent(**_):
        raise RuntimeError("share_oracle: not in the cache")

    monkeypatch.setattr(report_b, "prepare", absent)
    assert report.main([]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "not in the cache" in out.err


def test_main_draft_exit_code_2(monkeypatch, capsys):
    monkeypatch.setattr(report_b, "prepare", lambda **_: fake_report.empty_data(draft=True, missing=["x missing"]))
    monkeypatch.setattr(report, "SECTIONS", [("CONSERVATION", lambda v, ek: ek.append(("x", True)))])
    assert report.main(["--draft"]) == 2
    assert "DRAFT" in capsys.readouterr().out


# ------------------------------------------------------------- end to end (fake, complete ReportData)


def test_full_report_eight_questions_and_conservation(capsys):
    v = fake_report.full_data()
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0, capsys.readouterr().err
    headings = [x[4:-4] for x in text.splitlines() if x.startswith("=== ")]
    assert headings == [name for name, _ in report.SECTIONS]
    for n in range(1, 9):
        lines = [x for x in text.splitlines() if x.startswith(f"QUESTION {n} · ")]
        assert len(lines) == 1, (n, lines)
    assert "[missing" not in text and "DRAFT" not in text
    q3 = next(x for x in text.splitlines() if x.startswith("QUESTION 3 · "))
    assert "way" in q3 and "hold-back" in q3                   # the cap split by matched hold-back (R43)
    assert "R29" not in text
    assert "run with the cap" not in text and "Ruling R46" in text
    assert "overall (the whole Collection) 67" in text and "ahead on 5/5 paths" in text
    assert "checks held" in text
    # the same output twice (no time printed)
    assert report.buffered(lambda: report.body(fake_report.full_data()))[1] == text


def test_full_report_numbers_english(capsys):
    text = report.buffered(lambda: report.body(fake_report.full_data()))[1]
    from retail_analytics import number_check as nc

    unformatted = [m.group(1) for m in nc.NUMBER.finditer(text) if not nc.valid(m.group(1))]
    # dates (2025-03-17) and ids (MDL0553, S029) are separate digit runs; no decimal comma
    assert unformatted == [], unformatted[:20]


@pytest.mark.parametrize("breaking", ["scheduled_differs", "fixed_rpt_differs", "demo_file_differs",
                                      "sales_exceed_demand", "path0_key_differs", "story_source_differs",
                                      "matched_source_differs", "matched_goods_differ",
                                      "path_inputs_from_path0", "cluster_clipped", "cluster_goods_differ",
                                      "cluster_share_identity_differs", "cluster_candidate_missing",
                                      "cluster_calibration_differs", "existing_key_differs",
                                      "path_cluster_candidate_missing", "path_cluster_goods_differ",
                                      "cluster_clusters_stale", "cluster_calibration_stale",
                                      "cluster_calibration_decision_day", "cluster_k1_on_path", "cluster_k3_clipped",
                                      "path_cluster_k3_from_path0"])
def test_full_report_empty_when_conservation_breaks(breaking, capsys):
    v = fake_report.full_data()
    fake_report.break_(v, breaking)
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "conservation broken" in capsys.readouterr().err


def test_existing_keys_empty_skips_their_checks(monkeypatch):
    """The English EXISTING_KEYS is empty until the first English run records the share block's keys
    (game.py): the report then runs without those five checks (the count drops by five)."""
    v = fake_report.full_data()
    with_keys = report.buffered(lambda: report.body(v))[1]
    monkeypatch.setattr(game, "EXISTING_KEYS", {})
    without = report.buffered(lambda: report.body(fake_report.full_data()))[1]
    count = lambda t: int(next(x for x in t.splitlines() if "checks held" in x).split()[0].replace(",", ""))  # noqa: E731
    assert count(with_keys) - count(without) == len(game.EXISTING_KEY_RUNS) == 5


def test_cluster_section_question7(capsys):
    """The CLUSTER section (Store Clustering QUESTION 7): one `CLUSTER QUESTION 7 · ` line (apart from Initial
    Allocation's QUESTION 7), the cluster arms in the path 0 comparison table, the ML and hidden arms on the
    paths; the calibration's choice is printed; the one-decimal differences are the two-decimal ones rounded
    once."""
    v = fake_report.full_data()
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0
    section = text[text.index("=== CLUSTER ==="):text.index("=== NARRATIVE ASSUMPTIONS ===")]
    line = [x for x in text.splitlines() if x.startswith("CLUSTER QUESTION 7 · ")]
    assert len(line) == 1 and line[0] in section
    assert len([x for x in text.splitlines() if x.startswith("QUESTION 7 · ")]) == 1      # Initial Allocation's
    for lb, _ in report.CLUSTER_ARMS:
        assert f"  {lb}" in section
    assert "chosen (effective level): subcategory × price_segment × fit 210" in section
    assert "S027 (new) ML cluster 1" in section
    o = v.game["runs"]
    ml, lk = o["cluster_ml"]["metrics"]["availability"], o["share_lookalike_uncapped"]["metrics"]["availability"]
    expected = report.signed(report.one_decimal(report.diff(lk, ml, 2)), 1)
    assert f"(lookalike {report.pct(lk, 1)}, {expected} pts, ahead;" in line[0]
    assert "on the paths ML is ahead in availability of lookalike on 5/5" in line[0]
    # K3: Lumoda's groups (Ruling R21) — the table row, the differences, the conditional words in QUESTION 7
    k3, lu = o["cluster_k3"]["metrics"]["availability"], o["lumoda"]["metrics"]["availability"]
    assert "  cluster: region × sales volume grid (K3)" in section and "cluster_k3: 5,354 candidates" in section
    assert "cluster_k3 − lumoda (plan by Lumoda's groups" in section and "cluster_ml − cluster_k3 (ML cluster" in section
    assert "cluster_k3 − lookalike:" in section
    one = report.signed(report.one_decimal(report.diff(lu, k3, 2)), 1)
    assert f"cluster_k3 − lumoda {one}" in section and "cluster_ml − cluster_k3 " in section
    d = report.direction1(k3, lu)
    assert (f"Lumoda's groups (region × sales volume grid) {report.pct(k3, 1)} (against Lumoda's store plan {one} pts, "
            f"{d};") in line[0]
    assert (f"ML cluster against the grid {report.signed(report.one_decimal(report.diff(k3, ml, 2)), 1)} pts, "
            f"{report.direction1(ml, k3)})") in line[0]
    # K3 on the paths too (Ruling R23): the grid per path, the rows, the pairs and the paths' direction in QUESTION 7
    pl = v.paths["paths"]
    assert section.count("    K3 (Lumoda's groups): rebuilt") == len(pl) - 1
    assert "    K3 (Lumoda's groups): clusters.json" in section and "    cluster_k3   " in section
    assert "  cluster_ml − cluster_k3: availability " in section and "  cluster_k3 − lumoda: availability " in section
    b = {k_: [pl[p]["runs"][k_]["metrics"]["availability"] for p in sorted(pl, key=int)]
         for k_ in ("cluster_ml", "cluster_k3", "lumoda")}
    mk, kl = report.path_diffs(b["cluster_ml"], b["cluster_k3"], 2), report.path_diffs(b["cluster_k3"], b["lumoda"], 2)
    assert (f"on the paths the ML cluster against Lumoda's groups is {report.path_direction(mk)} (median diff "
            f"{report.signed(report.one_decimal(mk['median']), 1)} pts)") in line[0]
    assert f"Lumoda's groups against Lumoda's store plan {report.path_direction(kl)}" in line[0]
    # the path 0 tables are aligned: the longest label (K3) fits the column
    lines = section.splitlines()
    for i in [j for j, x in enumerate(lines) if x.startswith("  arm ")]:
        table = lines[i:i + 1 + len(report.CLUSTER_ARMS) + len(report.CLUSTER_COMPARISON)]
        assert len({len(x) for x in table}) == 1, table


def test_path_direction_conditional():
    """The paths' direction from the printed two-decimal differences: ahead on all / behind on all / mixed
    (level ones apart)."""
    f = lambda a, b: report.path_diffs(a, b, 2)  # noqa: E731
    assert report.path_direction(f([70.1, 70.2], [70.0, 70.0])) == "ahead on all 2 paths"
    assert report.path_direction(f([69.9, 69.8], [70.0, 70.0])) == "behind on all 2 paths"
    assert report.path_direction(f([70.1, 69.9, 70.001], [70.0, 70.0, 70.0])) == \
        "ahead on 1/3 paths, behind on 1/3, level on 1/3"
    assert report.path_direction(f([70.1, 69.9], [70.0, 70.0])) == "ahead on 1/2 paths, behind on 1/2"


def test_without_cluster_runs_missing_in_draft_empty_in_final(capsys):
    """If the cluster runs are not there yet (the checker runs the grid later): in a draft the CLUSTER section
    prints the calibration, then is cut with "[missing: …]" and the other sections go on (a draft cannot be a
    source for the articles); in final mode the report is empty."""
    v = fake_report.full_data()
    v.valid -= {s_.name for s_ in report.game.GRID["cluster"]}
    v.game["inputs"].pop("cluster")
    v.draft = True
    for p, y_ in v.paths["paths"].items():
        for short in report.game.PATH_CLUSTER_ARMS:
            y_["runs"].pop(short)
            v.path_valid.discard((p, short))
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0, capsys.readouterr().err
    section = text[text.index("=== CLUSTER ==="):text.index("=== NARRATIVE ASSUMPTIONS ===")]
    assert "--- calibration (SS24" in section and "[missing: game.json inputs.cluster" in section
    assert "CLUSTER QUESTION 7" not in text and "=== CONSERVATION ===" in text and "DRAFT" in text
    v2 = fake_report.full_data()
    v2.valid.discard("cluster_ml")
    assert report.buffered(lambda: report.body(v2)) == (1, "")
    assert "CLUSTER: missing: cluster_ml" in capsys.readouterr().err


def test_without_store_clustering_the_cluster_section_names_the_package(monkeypatch, capsys):
    """Without the English port of the Store Clustering case the CLUSTER section stops with a message that
    names the package (draft: "[missing: store_clustering …]"; final: an empty report)."""
    import importlib

    real = importlib.import_module

    def no_clustering(name, *a, **k):
        if name.split(".")[0] == report_b.CLUSTERING_PACKAGE:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real(name, *a, **k)

    monkeypatch.setattr(report_b.importlib, "import_module", no_clustering)
    v = fake_report.full_data()
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "store_clustering" in capsys.readouterr().err
    v.draft = True
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0 and "[missing: store_clustering" in text


def test_oracle_independence_fails_could_not_be_measured(capsys):
    v = fake_report.full_data()
    v.independence["share_oracle"] = False
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0
    assert "could not be measured" in text
    assert "oracle could not be measured" in _question(text, 2)


def test_narrative_assumptions_printed(capsys):
    report.narrative_section(None, [])
    out = capsys.readouterr().out
    for key, value in report.NARRATIVE_ASSUMPTIONS.items():
        assert key in out and str(value) in out


# ------------------------------------------------------------- the cache record (report_b)


def _meta(**extra):
    m = {"name": "k", "parameters": {}, "types": {}, "demand_seed": None, "operations_seed": 2026, "scale": "full",
         "n_days": None, "code": "code1", "data": ["lumoda-v4.duckdb", 1, 2], "versions": {"numpy": "2"}}
    m.update(extra)
    m["key"] = report_b.engine._digest({a: m[a] for a in report_b.KEY_FIELDS if a in m})
    return m


def test_record_problems():
    m = _meta()
    current = {"code": "code1", "data": ["lumoda-v4.duckdb", 1, 2], "versions": {"numpy": "2"}}
    assert report_b.record_problems(m, m["key"], current) == []
    assert report_b.record_problems(m, "other", current) == ["key differs from the measured record's"]
    assert report_b.record_problems(m, m["key"], {**current, "code": "code2"}) == ["code differs from today's"]
    broken = {**m, "parameters": {"x": 1}}
    assert "the digest of the meta fields does not give the key" in report_b.record_problems(broken, m["key"], current)


def test_cache_does_not_run_or_delete_a_missing_run_follows_the_alias(tmp_path):
    m = _meta()
    current = {a: m[a] for a in ("code", "data", "versions")}
    ob = report_b.Cache({"k": {"key": m["key"]}, "k2": {"key": m["key"], "same_as": "k"}},
                        folder=tmp_path, current=current)
    with pytest.raises(RuntimeError, match="measured record"):
        ob.open("absent")
    with pytest.raises(RuntimeError, match="not in the cache"):
        ob.open("k")
    d = tmp_path / f"k_{m['key'][:20]}"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({**m, "tables": ["sales"], "logs": ["initial_allocation"]}),
                                 encoding="utf-8")
    with pytest.raises(RuntimeError, match="file missing"):
        ob.open("k")
    assert d.exists()                                                  # does not delete, as engine.run would
    (d / "table_sales.parquet").write_bytes(b"")
    (d / "truth.parquet").write_bytes(b"")
    pd.DataFrame({"day": [1], "arg0": [0], "index": [2], "value": [3]}).to_parquet(d / "log_initial_allocation.parquet")
    k = ob.open("k")
    assert k.meta["key"] == m["key"] and list(k.logs["initial_allocation"]["value"]) == [3]
    assert ob.open("k2").folder == d and ob.opened == {"k", "k2"}


def test_arm_decision_summary():
    log = pd.DataFrame({
        "day": [5] * 6, "arg0": [0, 0, 0, 1, 7, 7], "index": [0, 1, 2, -1, 0, 3], "value": [2, 0, 3, 0, 4, 1],
        "arm": [True, True, True, True, False, False], "U": [6, 6, 6, 4, -1, -1], "total": [5, 5, 5, 4, -1, -1],
        "t": [0.0] * 4 + [float("nan")] * 2, "level": [-1] * 6, "at_cap": [1, 1, 1, 0, -1, -1],
        "fallback": [False] * 6})
    oz = report_b.arm_decision_summary(log).set_index("arg0")
    assert list(oz.index) == [0, 1]                                    # option 7, handed to Lumoda, is not there
    assert oz.loc[0, "U"] == 6 and oz.loc[0, "shipped"] == 5 and oz.loc[0, "candidate"] == 3 and oz.loc[0, "at_cap"] == 1
    assert oz.loc[1, "candidate"] == 0 and oz.loc[1, "shipped"] == 0    # a decision without candidates: the sentinel row


def test_log_columns_are_the_policys():
    """The policy log's columns the report reads (`report_b.arm_decision_summary`, `cluster_check`) are
    `policy.LOG_COLUMNS`."""
    from initial_allocation import policy

    assert {"arg0", "index", "value", "arm", "U", "total", "t", "level", "at_cap", "fallback"} <= set(policy.LOG_COLUMNS)


# ------------------------------------------------------------- R50: the questions' arithmetic and labels


def _set(v, name, value, leftover=None):
    o = v.game["runs"][name]["metrics"]
    o["availability"] = value
    if leftover is not None:
        o["season_end_leftover_pct"] = leftover


def _question(text: str, n: int) -> str:
    return next(x for x in text.splitlines() if x.startswith(f"QUESTION {n} · "))


def test_question3_total_way_plus_hold_back():
    v = fake_report.full_data()
    _set(v, "share_lookalike_uncapped", 69.51, 19.65)       # printed 69.5 / 19.6
    _set(v, "matched_lookalike", 70.64, 18.22)              # 70.6 / 18.2
    _set(v, "share_lookalike_capped", 70.46, 18.12)         # 70.5 / 18.1
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0
    q3 = _question(text, 3)
    # adds up with two decimals; the one-decimal form is the two-decimal value rounded once (R53): −0.18 → −0.2,
    # not the difference of one-decimal levels (70.5 − 70.6 = −0.1)
    assert "availability total +0.95 = way −0.18 + hold-back +1.13 (to one decimal +1.0 / −0.2 / +1.1)" in q3
    assert "leftover total −1.53 = way −0.10 + hold-back −1.43 (to one decimal −1.5 / −0.1 / −1.4)" in q3
    assert "capped − matched (way): initial alloc." in text and "avail. −0.18" in text


def test_question8_direct_plus_reaction():
    v = fake_report.full_data()
    k = v.game["runs"]
    _set(v, "lumoda", 68.98)
    k["lumoda_scheduled"]["metrics"] = dict(k["lumoda"]["metrics"])
    _set(v, "share_forecast_uncapped", 70.41)
    _set(v, "fixed_forecast", 70.41)
    _set(v, "share_oracle", 71.23)
    _set(v, "fixed_oracle", 70.94)
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0
    q8 = _question(text, 8)
    assert ("forecast total +1.43 = direct +1.43 + reaction 0.00 (to one decimal +1.4 / +1.4 / 0.0; direct share 100%)"
            in q8)
    # +2.25 → +2.3 and +1.96 → +2.0 (not +2.2 and +1.9 from one-decimal levels); the direct share the same
    # calculation as the table's
    assert "oracle total +2.25 = direct +1.96 + reaction +0.29 (to one decimal +2.3 / +2.0 / +0.3; direct share 87%)" in q8
    assert "total +2.25 = direct +1.96 + reaction +0.29 (direct share 87%)" in text
    assert "+ +" not in q8


def test_question6_lowest_from_the_hold_back_runs_and_the_label_from_the_resolution():
    v = fake_report.full_data()
    v.game["runs"]["hold_lumoda_t45_ros"]["metrics"]["size_loss_share"] = 20.0
    v.game["runs"]["share_equal"]["metrics"]["size_loss_share"] = 60.0
    q6 = _question(report.buffered(lambda: report.body(v))[1], 6)
    assert "lowest hold_lumoda_t45_ros 20.0% (holds back in the DC)" in q6
    assert "highest share_equal 60.0% (ships everything)" in q6
    assert report.holds_back({"resolution": {"hold": 0.0, "cap": True}})
    assert report.holds_back({"resolution": {"hold": None, "cap": False}})
    assert not report.holds_back({"resolution": {"hold": 0.0, "cap": False}})


def test_question6_tie_breaks_by_the_turkish_run_name():
    """A tie in the size loss share breaks by run name in the Turkish order (`ordering.run_key`):
    share_lookalike_uncapped (pay_benzer_tavansiz) before share_equal (pay_esit), though the English names
    sort the other way."""
    v = fake_report.full_data()
    for name, e in v.game["runs"].items():
        if "same_as" not in e:
            e["metrics"]["size_loss_share"] = 40.0
    v.game["runs"]["share_equal"]["metrics"]["size_loss_share"] = 10.0
    v.game["runs"]["share_lookalike_uncapped"]["metrics"]["size_loss_share"] = 10.0
    q6 = _question(report.buffered(lambda: report.body(v))[1], 6)
    assert "lowest share_lookalike_uncapped 10.0%" in q6
    assert sorted(["share_equal", "share_lookalike_uncapped"]) == ["share_equal", "share_lookalike_uncapped"]
    assert ordering.run_key("share_lookalike_uncapped") < ordering.run_key("share_equal")


def test_question5_signal_only_by_the_threshold():
    cal = {"gamma_availability_range_pts": 0.0316, "gamma_threshold_pts": 0.3, "uncertainty_spearman": 0.1067}
    assert "the signal of the measure is weak" in report.signal_text(cal)
    assert "0.03 pts < threshold 0.3" in report.signal_text(cal)
    assert "weak" not in report.signal_text({**cal, "gamma_availability_range_pts": 0.5})
    assert report.signal_text({"uncertainty_spearman": 0.1}) == "Spearman 0.100"


def test_path_one_decimal_median_is_the_two_decimal_one_rounded():
    v = fake_report.full_data()
    for p, (a, c) in enumerate([(69.51, 68.98), (69.75, 69.01), (69.46, 68.75), (69.31, 68.71), (69.81, 68.95)]):
        y_ = v.paths["paths"][str(p)]["runs"]
        y_["lookalike"]["metrics"] = {**y_["lookalike"]["metrics"], "availability": a}
        y_["lumoda"]["metrics"] = {**y_["lumoda"]["metrics"], "availability": c}
    text = report.buffered(lambda: report.body(v))[1]
    line = next(x for x in text.splitlines() if x.startswith("  lookalike − lumoda: +0.5 ·"))
    assert "| median +0.7 ·" in line                 # the two-decimal median +0.71 → +0.7 (not +0.8)
    assert "median diff +0.71" in text


# ------------------------------------------------------------- R53: one quantity, one value


def test_question2_difference_and_closed_share_from_the_two_decimal_difference():
    v = fake_report.full_data()
    _set(v, "lumoda", 68.98)
    v.game["runs"]["lumoda_scheduled"]["metrics"] = dict(v.game["runs"]["lumoda"]["metrics"])
    _set(v, "share_lookalike_uncapped", 69.51)
    _set(v, "share_oracle", 71.23)
    q2 = _question(report.buffered(lambda: report.body(v))[1], 2)
    assert "oracle 71.2% (+2.3 pts)" in q2                      # +2.25 rounded
    assert "lookalike 69.5% (+0.5 pts)" in q2
    assert "closed of the gap between the oracle and Lumoda: availability 24%" in q2   # 0.53 ÷ 2.25 (0.5 ÷ 2.2 = 23%)


def test_question4_one_decimal_is_the_tables_two_decimals_rounded():
    v = fake_report.full_data()
    _set(v, "hold_lumoda_t00", 68.98, 19.77)
    _set(v, "hold_lumoda_t30", 70.85, 17.77)
    text = report.buffered(lambda: report.body(v))[1]
    assert "t 30% − t 0%: availability +1.87 · leftover −2.00" in text
    q4 = _question(text, 4)
    assert "Lumoda share × lumoda: t 0% → 30% +1.9 pts availability, −2.0 pts leftover" in q4   # not 70.8 − 69.0 = 1.8


# ------------------------------------------------------------- cluster arms (report_b)


def _cluster_run(candidates, level=-1, fallback=False, share_identity=None):
    """A fake cluster run log: `candidates` [(option index, store index)] the candidates in the arm's decision."""
    from types import SimpleNamespace

    log = pd.DataFrame({"arm": True, "arg0": [o for o, _ in candidates] + [0],
                        "index": [m for _, m in candidates] + [-1], "level": level, "fallback": fallback})
    meta = {"types": {"initial_allocation": "initial_allocation.policy.OracleArm"},
            "policies": {"initial_allocation": {"parameters": {"arm": "oracle", "early_demand": share_identity}}}}
    return SimpleNamespace(meta=meta, logs={"initial_allocation": log})


def test_cluster_check():
    """`cluster_check`: the run's share identity, the dictionary's identity from content, the candidates of the
    decisions in the dictionary and positive, the level and the fallback."""
    from types import SimpleNamespace

    from initial_allocation.policy import OracleArm

    w = SimpleNamespace(options=pd.DataFrame({"option_id": ["O1", "O2"]}),
                        stores=pd.DataFrame({"store_id": ["S1", "S2", "S3"]}))
    shares = [["O1", "S1", 1.5], ["O1", "S2", 0.5], ["O2", "S3", 2.0], ["O2", "S1", 0.0]]
    identity = OracleArm(None, None, early_demand={(o, m): x for o, m, x in shares}).parameters()["early_demand"]
    record = {"share": identity, "shares": shares}
    d = report_b.cluster_check(_cluster_run([(0, 0), (0, 1), (1, 2)], share_identity=identity), record, w)
    assert (d["identity_run"], d["identity_dict"], d["identity_log"]) == (identity, identity, identity)
    assert ((d["candidate"], d["candidates_in_dict"], d["candidate_positive"], d["candidate_stores"], d["dict_pairs"])
            == (3, 3, 3, 3, 4))
    assert d["level"] == [-1] and d["fallback"] == 0 and d["arm"] == "oracle"
    d = report_b.cluster_check(_cluster_run([(0, 0), (0, 2), (1, 0)], share_identity="x"), record, w)
    assert (d["candidate"], d["candidates_in_dict"], d["candidate_positive"]) == (3, 2, 1)   # O1-S3 absent, O2-S1 zero
    assert d["identity_run"] != d["identity_dict"]
    assert report_b.cluster_check(_cluster_run([(0, 0)]), None, w)["identity_dict"] is None


def test_cluster_agreement_clusters_json():
    """Path 0's clusters (clusters.json in git) against the hidden segment: ML among the clustered ARI 1.000
    (Task 7); the only store where ML and the hidden segment diverge is the new S027 (5-NN into a cluster whose
    majority is another segment)."""
    pytest.importorskip("store_clustering.game", reason="the English port of the Store Clustering case "
                                                        "(store_clustering) is not installed")
    u = report_b.cluster_agreement()
    assert (u["candidate"], u["clustered"]) == (69, 67)
    assert u["structure"]["ml"]["ari_clustered"] == pytest.approx(1.0)
    assert u["structure"]["hidden"]["ari"] == pytest.approx(1.0)
    assert u["structure"]["k2"]["ari_clustered"] < 0.1
    assert [(a["store_id"], a["new"]) for a in u["diverging"]] == [("S027", True)]


def test_cluster_calibration_choice_by_effective_level(capsys):
    """The tie-break ("finer level first") can show the choice with a finer first level: if in k2's row first
    level 0, minimum sample 80 every option is on the overall level, the report prints the effective level
    first and says the share equals first level 4; it does not print the finer level's name as the choice."""
    v = fake_report.full_data()
    for r in v.cluster_cal["table"]:
        if (r["structure"], r["start"], r["min_count"]) == ("k2", 0, 80):
            r["level_full"] = {"4": 210}
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0, capsys.readouterr().err
    line = next(x for x in text.splitlines() if "chosen (effective level): overall 210" in x)
    assert "first level 0, minimum sample 80 (the share the same as with first level 4)" in line
    assert "subcategory" not in line
    assert report.effective_level({"3": 100, "4": 110}) is None and report.effective_level({"3": 210, "4": 0}) == 3


# ------------------------------------------------------------- canonical order


# The words of a run name, English → Turkish (glossary/library.tsv kinds ia_run, ia_arm, ia_block):
# the Turkish name of a run, to prove `ordering.RUN_ORDER`
_RUN_NAME_WORDS = {
    "share": "pay", "equal": "esit", "lookalike": "benzer", "forecast": "tahmin", "oracle": "kahin",
    "capped": "tavanli", "uncapped": "tavansiz", "matched": "es", "fixed": "sabit", "hold": "tut",
    "best": "eniyi", "ros": "hiz", "uncertainty": "belirsizlik", "cluster": "kume", "hidden": "gizli",
    "scheduled": "takvimli", "cal": "kal",
}


def _run_name_tr(name: str) -> str:
    """The Turkish name of a run (`share_lookalike_capped` → `pay_benzer_tavanli`; the path prefix
    `p<n>_` → `y<n>_`)."""
    out = []
    for i, w in enumerate(str(name).split("_")):
        if i == 0 and len(w) > 1 and w[0] == "p" and w[1:].isdigit():
            out.append("y" + w[1:])
        else:
            out.append(_RUN_NAME_WORDS.get(w, w))
    return "_".join(out)


def test_run_names_sort_by_their_turkish_names():
    """`ordering.RUN_ORDER` holds every grid, path and calibration run, in the order of their Turkish
    names (glossary library.tsv, kinds ia_run / ia_arm / ia_block where it has them), and `run_key`
    sorts English run names in the Turkish order."""
    words = {"pay", "esit", "benzer", "tahmin", "kahin", "tavanli", "tavansiz", "es", "sabit", "tut", "eniyi",
             "hiz", "belirsizlik", "kume", "gizli", "takvimli", "kal", "lumoda", "demo", "k1", "k2", "k3", "ml"}
    names = list(game.all_run_specs())
    for p in range(1, 5):
        names += [s_.name for _, s_ in game.path_list(p, fake_report.CAL)]
    names += [f"cal_{a}_{c}" for a in ("lookalike", "forecast") for c in ("capped", "uncapped")]
    names += [f"cal_uncertainty_g{calibration._gamma_name(g)}" for g in calibration.GAMMA_GRID]
    names += [r["name"] for r in fake_report.CAL["simulation"]]
    names = sorted(set(names))
    assert set(names) == set(ordering.RUN_ORDER)
    for name in names:
        tr = _run_name_tr(name)
        for w in tr.split("_"):
            assert w in words or w.startswith(("t", "g", "y")) and w[1:].replace(".", "").isdigit(), (name, tr)
    expected_tr = sorted(_run_name_tr(n) for n in names)
    assert [_run_name_tr(n) for n in ordering.RUN_ORDER] == expected_tr
    assert [_run_name_tr(n) for n in sorted(names, key=ordering.run_key)] == expected_tr
    assert ordering.run_key("unknown_run") > ordering.run_key("p4_forecast")
    assert _run_name_tr("hold_best_t15_ros") == "tut_eniyi_t15_hiz"
    assert _run_name_tr("p3_cluster_hidden") == "y3_kume_gizli"
    assert _run_name_tr("lumoda_scheduled") == "lumoda_takvimli"
    if _MAP.is_file():
        rows = [ln.split("	") for ln in _MAP.read_text(encoding="utf-8").splitlines()[1:]]
        runs = {r[2]: r[1] for r in rows if len(r) > 2 and r[0] == "ia_run"}
        assert runs
        for en, tr in runs.items():
            assert _run_name_tr(en) == tr, (en, tr)


def test_size_sets_in_the_turkish_order():
    """`ordering.LABELS["size_set"]` lists the English size sets in the order of their Turkish names
    (glossary values.tsv, domain size_set)."""
    from retail_lab_data import glossary

    sets = glossary.load().domains["size_set"]          # Turkish → English
    assert [sets[v] for v in sorted(sets)] == list(ordering.LABELS["size_set"])


# ------------------------------------------------------------- parity (the Turkish fake report)

_TR_FAKE = Path(__file__).resolve().parents[1] / "output" / "parity" / "tr_fake_report.txt"


@pytest.mark.parity
def test_fake_report_equals_turkish_line_by_line():
    """The English report of the fake inputs equals the Turkish report of the Turkish fake inputs
    (`tests/sahte_rapor.py`, the same numbers) line by line: the same lines, and in every line the same
    numbers and ids in the same order (`tests/parity/lines.py`). The Turkish side:
    `tests/parity/tr_fake_report.py`."""
    if not _TR_FAKE.is_file():
        pytest.skip(f"no Turkish fake report: {_TR_FAKE} (tests/parity/tr_fake_report.py writes it)")
    from tests.parity import lines

    en = report.buffered(lambda: report.body(fake_report.full_data()))[1]
    problems = lines.compare(_TR_FAKE.read_text(encoding="utf-8"), en)
    assert not problems, f"{len(problems)} problems:\n" + "\n".join(problems[:10])
