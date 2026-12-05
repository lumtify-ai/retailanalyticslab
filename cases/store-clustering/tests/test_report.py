"""report.py: the English format, differences from the printed values, rounding once, buffer + conservation
(if broken stdout empty, exit 1), the section order (spec §5), each of the seven headline questions' line and
section, a stale / missing input, the draft mode. No real data (the fake `result`); the end-to-end run by hand
(`report.py > output/report.txt`, two runs byte for byte the same)."""

import json
import re

import pytest

import report
import scenarios
from store_clustering import game
from tests import fake_result

# --------------------------------------------------------------------------- format


def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89"
    assert report.s(824165) == "824,165"
    assert report.s(0.555, 2) == "0.56" and report.s(-3.2, 1) == "−3.2"
    assert report.s(float("nan")) == "—" and report.s(None) == "—"
    assert report.y(0.1234) == "12.3%" and report.y(-0.032) == "−3.2%" and report.y(None) == "—"
    assert report.pct(68.97698) == "69.0%" and report.pct(-4.56) == "−4.6%"
    assert report.signed(1.234, 2) == "+1.23" and report.signed(-0.32, 2) == "−0.32"
    assert report.signed(0.001, 2) == "0.00"
    assert report.try_(116405702.4) == "TRY 116,405,702 (TRY 116.4 million)"
    assert report.count_share(55, 67) == "55/67 (82.1%)" and report.share(0.0371) == "3.7%"


def test_minus_zero_not_printed():
    assert report.s(-0.0004, 3) == "0.000" and report.s(-0.4) == "0" and report.pct(-0.04) == "0.0%"


def test_rounding_half_up_and_printed_value():
    for x in (1.005, 2.675, 0.8505, 13.47, 0.6415):
        for n in (0, 1, 2, 3):
            assert report.s(report.shown(x, n), n) == report.s(x, n)
    assert report.s(0.2805, 3) == "0.281" and report.s(2.675, 2) == "2.68"   # half up from the short decimal form
    assert report.diff(0.6415, 0.8034, 3) == pytest.approx(0.161)            # 0.803 − 0.642
    assert report.ratio(13.47, 19.24, 1, 1) == pytest.approx(13.5 / 19.2) and report.ratio(1, 0) is None


def test_one_decimal_two_decimals_rounded_once():
    for x2, x1 in ((0.95, 1.0), (-0.35, -0.4), (0.25, 0.3), (1.45, 1.5), (0.02, 0.0)):
        assert report.one_decimal(x2) == pytest.approx(x1)
    # the same quantity: the two-decimal difference 11.94 → 11.9; the difference of one-decimal levels 82.1 − 70.1
    # would be 12.0
    a, b = 100 * 47 / 67, 100 * 55 / 67
    assert report.diff1(a, b) == pytest.approx(11.9) and report.diff(a, b, 1) == pytest.approx(12.0)
    assert report.points(47 / 67, 55 / 67) == "+11.9 pts"


def test_stirling_and_scientific():
    assert report.stirling2(4, 2) == 7 and report.stirling2(5, 3) == 25 and report.stirling2(6, 6) == 1
    assert report.scientific(report.stirling2(67, 5)) == "5.6 × 10⁴⁴"
    # the exponent digits do not enter the number check (superscripts are not Unicode decimal digits)
    from retail_analytics import number_check
    assert number_check.report_numbers("about 5.6 × 10⁴⁴") == {"5.6"}


# ------------------------------------------------------------- buffer and conservation


def test_buffered_writes_nothing_to_stdout_if_conservation_breaks(capsys):
    def broken():
        print("=== DATA ===")
        report.conservation([("a number does not hold", False)])

    assert report.buffered(broken) == (1, "")
    caught = capsys.readouterr()
    assert caught.out == "" and "a number does not hold" in caught.err
    assert report.buffered(lambda: print("=== DATA ===")) == (0, "=== DATA ===\n")


def test_conservation_counts_and_names():
    assert report.conservation([("a", True), ("b", True)]) == 2
    with pytest.raises(AssertionError, match="conservation broken") as e:
        report.conservation([("holding", True), ("Σ group = total", False)])
    assert "Σ group = total" in str(e.value) and "holding" not in str(e.value)
    with pytest.raises(AssertionError, match="no check"):
        report.conservation([])


# ------------------------------------------------------------- fake input


def _input(tmp_path, result=None, *, clusters=True, demo=True):
    result = fake_result.result() if result is None else result
    tmp_path.mkdir(parents=True, exist_ok=True)
    paths = {"result_path": tmp_path / "result.json", "clusters_path": tmp_path / "clusters.json",
             "demo_path": tmp_path / "demo.json"}
    paths["result_path"].write_text(game.text(result), encoding="utf-8")
    if clusters:
        paths["clusters_path"].write_text(game.text(game.clusters_record(result)), encoding="utf-8")
    if demo:
        scenarios.write(scenarios.build(result), paths["demo_path"])
    return result, paths


def _data(tmp_path, result=None, draft=False, **kw):
    result, paths = _input(tmp_path, result, **kw)
    return report.prepare(**paths, draft=draft, code=result["code"], fingerprint=result["data_fingerprint"])


def _text(tmp_path, **kw) -> str:
    code, text = report.buffered(lambda: report.body(_data(tmp_path, **kw)))
    assert code == 0, text
    return text


def _sections(text: str) -> dict[str, str]:
    parts = re.split(r"^=== (.+) ===$", text, flags=re.M)
    return dict(zip(parts[1::2], parts[2::2]))


# ------------------------------------------------------------- sections and questions


def test_section_order_as_in_the_spec():
    assert [name for name, _ in report.SECTIONS] == [
        "DATA", "RULE", "FEATURES", "ML", "REFEREE", "STABILITY", "NEW STORE", "ABLATION", "STORY", "DEMO",
        "NARRATIVE ASSUMPTIONS", "CONSERVATION"]


def test_body_prints_the_sections_in_order(tmp_path):
    text = _text(tmp_path)
    assert [s[4:-4] for s in text.splitlines() if s.startswith("=== ")] == [name for name, _ in report.SECTIONS]
    assert "checks held" in _sections(text)["CONSERVATION"]


def test_seven_questions_once_each_in_their_section(tmp_path):
    section = _sections(_text(tmp_path))
    place = {1: "REFEREE", 2: "REFEREE", 3: "ABLATION", 4: "ABLATION", 5: "STABILITY", 6: "NEW STORE", 7: "ML"}
    for n, name in place.items():
        lines = [s for b in section.values() for s in b.splitlines() if s.startswith(f"QUESTION {n} · ")]
        assert len(lines) == 1, n
        assert lines[0] in section[name].splitlines(), (n, name)


def test_questions_from_the_printed_values(tmp_path):
    s = fake_result.result()
    section = _sections(_text(tmp_path))
    g = s["referee"]["groupings"]
    q1 = next(x for x in section["REFEREE"].splitlines() if x.startswith("QUESTION 1"))
    assert f"K1 region ARI {report.s(g['k1']['ari'], 3)}" in q1 and f"ARI {report.s(g['k2']['ari'], 3)}" in q1
    q6 = next(x for x in section["NEW STORE"].splitlines() if x.startswith("QUESTION 6"))
    assert "5-NN 7/8 (87.5%)" in q6 and "of the 1 real new stores 1 right on the segment (S09)" in q6


def test_two_runs_byte_for_byte_the_same(tmp_path):
    assert _text(tmp_path / "a") == _text(tmp_path / "b")


def test_no_time_line_printed(tmp_path):
    text = _text(tmp_path)
    assert not re.search(r"\b(sec|seconds?|minutes?)\b", text)


def test_lists_in_the_turkish_order(tmp_path):
    """The counts at an equal size sort by the Turkish order of their labels: in the fake K1 (Marmara 3 and Central
    Anatolia 3 among the clustered: Marmara < İç Anadolu in Turkish, the reverse of the English text; Mediterranean
    1 before Eastern Anatolia 1: Akdeniz < Doğu Anadolu); the K4 groups (warm_coast 1, cold 1, temperate 1 by
    sicak_sahil < soguk < ılıman)."""
    rule = _sections(_text(tmp_path))["RULE"]
    k1 = next(x for x in rule.splitlines() if x.startswith("  K1 region"))
    assert "Marmara 3 · Central Anatolia 3 · Mediterranean 1 · Eastern Anatolia 1" in k1
    k4 = next(x for x in rule.splitlines() if x.startswith("  K4 location"))
    assert "metro 3 · continental 2 · warm_coast 1 · cold 1 · temperate 1" in k4


# ------------------------------------------------------------- conservation, stale and missing input


def test_broken_conservation_empty_output(tmp_path, capsys):
    s = fake_result.result()
    s["referee"]["groupings"]["k1"]["crosstab"]["values"][0][0] += 1        # the crosstab total does not hold
    code, text = report.buffered(lambda: report.body(_data(tmp_path, s)))
    assert (code, text) == (1, "")
    assert "REFEREE: k1 crosstab total" in capsys.readouterr().err


def test_clusters_json_different_breaks_conservation(tmp_path, capsys):
    s, paths = _input(tmp_path)
    k = json.loads(paths["clusters_path"].read_text(encoding="utf-8"))
    k["ml"]["label"]["S01"] = 2
    paths["clusters_path"].write_text(json.dumps(k), encoding="utf-8")
    v = report.prepare(**paths, code=s["code"], fingerprint=s["data_fingerprint"])
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "clusters.json" in capsys.readouterr().err


def test_demo_file_different_empty_output(tmp_path):
    s, paths = _input(tmp_path)
    d = json.loads(paths["demo_path"].read_text(encoding="utf-8"))
    d["results"]["S1|4"]["summary"]["referee_ari"] = 0.0
    paths["demo_path"].write_text(json.dumps(d), encoding="utf-8")
    v = report.prepare(**paths, code=s["code"], fingerprint=s["data_fingerprint"])
    assert report.buffered(lambda: report.body(v)) == (1, "")


def test_stale_code_or_data_error_in_final_mode(tmp_path):
    s, paths = _input(tmp_path)
    with pytest.raises(RuntimeError, match="package code"):
        report.prepare(**paths, code="other", fingerprint=s["data_fingerprint"])
    with pytest.raises(RuntimeError, match="v4 file"):
        report.prepare(**paths, code=s["code"], fingerprint=["x", 0, 0])
    with pytest.raises(RuntimeError, match="missing.json does not exist"):
        report.prepare(result_path=tmp_path / "missing.json", clusters_path=paths["clusters_path"],
                       demo_path=paths["demo_path"], code=s["code"], fingerprint=s["data_fingerprint"])


def test_missing_clusters_and_demo_error_in_final_mode(tmp_path):
    s, paths = _input(tmp_path, clusters=False, demo=False)
    with pytest.raises(RuntimeError, match="clusters.json does not exist"):
        report.prepare(**paths, code=s["code"], fingerprint=s["data_fingerprint"])


def test_draft_prints_the_stale_and_lists_it(tmp_path):
    s, paths = _input(tmp_path, demo=False)
    v = report.prepare(**paths, draft=True, code="other", fingerprint=s["data_fingerprint"])
    code, text = report.buffered(lambda: report.body(v))
    assert code == 0
    assert "DRAFT: 2 missing or stale inputs" in text and "[missing: the demo file is not up to date]" in text


def test_main_empty_stdout_and_exit_codes(tmp_path, monkeypatch, capsys):
    v = _data(tmp_path)
    v2 = _data(tmp_path / "t", draft=True)
    monkeypatch.setattr(report, "prepare", lambda draft=False: (_ for _ in ()).throw(RuntimeError("no input")))
    assert report.main([]) == 1
    caught = capsys.readouterr()
    assert caught.out == "" and "no input" in caught.err

    monkeypatch.setattr(report, "prepare", lambda draft=False: v)
    assert report.main([]) == 0
    assert capsys.readouterr().out.startswith("Store Clustering — v4 report.")

    monkeypatch.setattr(report, "prepare", lambda draft=False: v2)
    assert report.main(["--draft"]) == 2


# ------------------------------------------------------------- review fixes


def _question(text: str, n: int) -> str:
    return next(x for x in text.splitlines() if x.startswith(f"QUESTION {n} · "))


def _row(rows, method, k):
    return next(r for r in rows if r["method"] == method and r["k"] == k)


def test_question3_question4_from_the_fixed_k_rows(tmp_path):
    s = fake_result.result()
    ab = s["ablation"]["sub_block"]
    _row(ab["S1+scale"], "kmeans", 3).update(ari=0.123, ari_k2=0.456)
    _row(ab["S1+scale"], "ward", 3).update(ari=0.777, ari_k2=0.778)       # another method: not chosen
    _row(ab["S1+scale"], "kmeans", 2).update(ari=0.666)                    # another k: not chosen
    _row(ab["S5"], "kmeans", 3).update(ari=0.234)
    _row(ab["S1_in_stock"], "ward", 3).update(ari=0.888)
    _row(ab["S1_in_stock"], "kmeans", 3).update(ari=0.345)
    s["ablation"]["agreement"]["S1|S1_in_stock"] = 0.567
    m = _text(tmp_path, result=s)
    q3, q4 = _question(m, 3), _question(m, 4)
    assert "at k = 3 S1 ARI 1.000 → S1 + scale 0.123" in q3 and "S5 0.234" in q3 and "→ S1 + scale 0.456" in q3
    assert "0.777" not in q3 and "0.666" not in q3
    assert "Ward k = 3 ARI 0.888" in q4 and "k-means S1 in stock 0.345" in q4 and "agreement with the raw partition 0.567" in q4


def test_question5_fields(tmp_path):
    q5 = _question(_text(tmp_path), 5)
    assert ("recommendation ARI between years 0.640 (7 stores)" in q5 and "in the bootstrap ARI 0.800" in q5
            and "change 12.5%" in q5 and "K2 sales volume grade ARI between years 0.830" in q5)


def test_question2_metro_group_count_and_its_check(tmp_path, capsys):
    q2 = _question(_text(tmp_path), 2)
    assert "K4 a single group" in q2                              # fake: three metro stores, K4 'metro'
    s = fake_result.result()
    s["referee"]["groupings"]["k4"]["split"]["metro"]["groups"] = 2
    code, text = report.buffered(lambda: report.body(_data(tmp_path / "b", s)))
    assert (code, text) == (1, "") and "K4 metro group count" in capsys.readouterr().err


def test_question6_new_store_count_from_the_data(tmp_path):
    assert "of the 1 real new stores 1 right on the segment (S09)" in _question(_text(tmp_path), 6)


def test_conditional_claims(tmp_path):
    m = _text(tmp_path / "a")
    assert "the null silhouette is within the tie margin" in m        # fake: all 0.05
    assert "would choose this partition" not in m                     # fake: S1 + scale's silhouette equals the candidates'
    s = fake_result.result()
    for b in s["ml"]["null_silhouette"]:
        if b["family"] == "S2":
            b["null_silhouette"] = 0.2
    for r in s["ablation"]["sub_block"]["S1+scale"]:
        if r["chosen"]:
            r.update(silhouette=0.40, ari_k2=0.6, ari=0.1)
    m = _text(tmp_path / "b", result=s)
    assert "the null silhouette is within the tie margin" not in m and "difference +0.150" in m
    assert "would choose this partition" in m
    for r in s["ablation"]["sub_block"]["S1+scale"]:
        if r["chosen"]:
            r.update(ari_k2=0.4)                                  # a high silhouette but not like revenue
    assert "would choose this partition" not in _text(tmp_path / "c", result=s)


def test_null_silhouette_no_difference_if_a_family_has_no_candidate(tmp_path):
    """If a family has no candidate the mean and the difference are not printed (no misleading difference from
    a mean fallen to 0)."""
    s = fake_result.result()
    s["ml"]["null_silhouette"] = [b for b in s["ml"]["null_silhouette"] if b["family"] == "S1"]
    m = _text(tmp_path, result=s)
    assert "mean null silhouette" not in m and "the null silhouette is within the tie margin" not in m
    assert "the null silhouette was measured only in the S1 candidates (no candidate in the S2 family)" in m


def test_calibration_window_printed(tmp_path):
    """Ruling R6: the feature window on the calibration season's decision day and the number of weeks with data."""
    data = _sections(_text(tmp_path))["DATA"]
    assert ("the calibration season's decision day 2024-02-09" in data
            and "feature window 2022-02-07 … 2024-02-04 (104 weeks)" in data
            and "the data starts on 2023-01-01, 57 completed weeks of the window carry data" in data)


@pytest.mark.parametrize("breaking, check", [
    ("k3_region", "RULE: the K3 label's region"),
    ("k3_grade", "RULE: the K3 label's region"),
    ("block_columns", "FEATURES: the same block has the same column count"),
    ("sub_blocks", "FEATURES: in the mix sub-blocks"),
])
def test_independent_conservations(tmp_path, capsys, breaking, check):
    """The K3 label holds with K1 and K2, the block columns across the families, the mix's sub-blocks with the
    definition (not a tautology: each compares two separately built values)."""
    s = fake_result.result()
    e = s["rule"]["labels"]
    if breaking == "k3_region":
        e["k3"]["S04"] = "Aegean×AB"
    elif breaking == "k3_grade":
        e["k3"]["S05"] = "Central Anatolia×AB"           # its K2 is C
    elif breaking == "block_columns":
        s["features"]["S2"]["block_columns"] = {"mix": 5}
    else:
        s["features"]["S1"]["sub_blocks"] = {"mix": 5}
    assert report.buffered(lambda: report.body(_data(tmp_path, s))) == (1, "")
    assert check in capsys.readouterr().err


def test_demo_byte_budget_checked(tmp_path, capsys):
    v = _data(tmp_path)
    v.demo_bytes = scenarios.BUDGET
    assert report.buffered(lambda: report.body(v)) == (1, "")
    assert "budget" in capsys.readouterr().err


def test_demo_and_report_the_same_rounding():
    for x in (0.2805, 0.8505, 1.0005, 0.6415, 0.12345, 0.3075):
        assert scenarios.round_to(x, 3) == report.shown(x, 3)
        assert report.s(scenarios.round_to(x, 3), 3) == report.s(x, 3)


def test_number_check_reads_every_report_number(tmp_path):
    """The shared number check (English format) reads the fake report's numbers: every printed number is in the
    format it accepts (comma thousands, point decimals)."""
    from retail_analytics import number_check
    text = _text(tmp_path)
    found = number_check.report_numbers(text)
    assert "87.5" in found and "1,000" not in text or "1,000" in found
    for line in text.splitlines():
        for n in number_check.NUMBER.findall(line):
            assert number_check.VALID.fullmatch(n), (n, line)
