"""The internals of report.py and report_b.py: English format, differences / ratios /
interpolated values from the printed values, buffer + conservation (stdout empty if broken),
section headings and their order, the cache record check, the diagnosis table and its
decomposition, the Turkish order of the diagnosis groups. No real data; the end-to-end run is
by hand (`report.py > output/report.txt`, two runs byte for byte the same)."""

import json

import numpy as np
import pandas as pd
import pytest

import report
import report_b

# --------------------------------------------------------------------------- format


def test_english_format():
    assert report.s(1234567.891, 2) == "1,234,567.89"
    assert report.s(1234567) == "1,234,567"
    assert report.s(0.555, 2) == "0.56"
    assert report.s(-3.2, 1) == "−3.2"
    assert report.s(float("nan")) == "—" and report.s(None) == "—"
    assert report.y(0.1234) == "12.3%" and report.y(-0.032) == "−3.2%" and report.y(None) == "—"
    assert report.pct(65.1021) == "65.1%" and report.pct(65.1021, 2) == "65.10%" and report.pct(-4.56) == "−4.6%"
    assert report.signed(1.234, 2) == "+1.23" and report.signed(-0.32, 2) == "−0.32"
    assert report.signed(0.001, 2) == "0.00" and report.signed(19866) == "+19,866"
    assert report.try_(7673800) == "TRY 7,673,800"


def test_negative_zero_not_printed():
    assert report.s(-0.004, 2) == "0.00" and report.s(-0.4) == "0" and report.pct(-0.04) == "0.0%"


def test_differences_from_printed_values():
    assert report.diff(100.4, 200.6) == 101
    assert report.diff(65.1021, 73.8705, 2) == pytest.approx(8.77)      # 73.87 − 65.10
    for x in (1.005, 2.675, 38904608.50914, 13.47):
        for n in (0, 1, 2):
            assert report.s(report.shown(x, n), n) == report.s(x, n)
    assert report.ratio(13.47, 19.24, 1, 1) == pytest.approx(13.5 / 19.2)
    assert report.ratio(1, 0) is None


def test_interpolate_from_printed_values():
    # two points on the frontier (stock, availability): (420,497, 70.44) and (443,229, 70.75); x = 428,097
    v = report.interpolate(428097, 420497, 70.4412, 443229, 70.7531, decimals_y=2)
    assert v == pytest.approx(70.44 + (70.75 - 70.44) * (428097 - 420497) / (443229 - 420497))
    with pytest.raises(ValueError):
        report.interpolate(500000, 420497, 70.44, 443229, 70.75)        # outside the range: no extrapolation


def test_unbound_cap():
    points = [(0.4, 59.91), (0.6, 62.01), (1.0, 65.10), (1.6, 66.39), (float("inf"), 67.11)]
    assert report.unbound_cap(points, 66.73) == 1.6
    assert report.unbound_cap(points, 70.0) is None
    assert report.unbound_cap(sorted(points, reverse=True), 60.5) == 0.4


def test_path_diffs():
    f = report.path_diffs([65.10, 64.07, 64.74], [65.00, 63.23, 64.41], 2)
    assert f["diffs"] == pytest.approx([0.10, 0.84, 0.33])
    assert f["median"] == pytest.approx(0.33) and f["positive"] == 3 and f["negative"] == 0 and f["n"] == 3


# ------------------------------------------------------------- buffer and conservation


def test_buffered_writes_nothing_to_stdout_if_conservation_breaks(capsys):
    def broken():
        print("=== DATA ===")
        report.conservation([("a number fails", False)])

    assert report.buffered(broken) == (1, "")
    caught = capsys.readouterr()
    assert caught.out == "" and "a number fails" in caught.err
    assert report.buffered(lambda: print("=== DATA ===")) == (0, "=== DATA ===\n")


def test_conservation_counts_and_names():
    assert report.conservation([("a", True), ("b", True)]) == 2
    with pytest.raises(AssertionError, match="conservation broken") as e:
        report.conservation([("holds", True), ("Σ group = total", False)])
    assert "Σ group = total" in str(e.value) and "holds" not in str(e.value)
    with pytest.raises(AssertionError, match="no checks"):
        report.conservation([])


def test_target_checks():
    s = report_b.TargetResult(name="k", safety_stock={}, monday=[pd.Timestamp("2025-09-01"), pd.Timestamp("2025-09-08")],
                              logged_target=np.array([100.0, 200.0]), new_target=np.array([100.0, 200.0 + 1e-8]),
                              **{a: np.zeros(2) for a in ("on_sale", "forecast", "forecast_raw", "ss_total", "target",
                                                          "target_raw", "total", "binding", "binding_zero", "demand")})
    assert all(ok for _, ok in report.target_checks(s))
    s.new_target = np.array([100.0, 200.01])                          # 5e-5 > tolerance (must be exact)
    assert not all(ok for _, ok in report.target_checks(s))


# ------------------------------------------------------------- sections


def test_section_order_as_the_spec():
    assert [name for name, _ in report.SECTIONS] == [
        "DATA", "DC", "CALIBRATION", "PATH 0", "LUMODA AND THE RULE", "PATHS", "LINE BREAKDOWN", "CARTONS AND CAP",
        "PRIORITY", "RULE TARGET", "CENSORING", "SIMPLE", "STORY", "DEMO", "NARRATIVE ASSUMPTIONS", "CONSERVATION"]


def test_body_prints_headings_in_order_conservation_last(monkeypatch):
    seen = []
    fake = [(name, (lambda name: lambda v, ex: (seen.append(name), ex.append((name, True))))(name))
            for name, _ in report.SECTIONS]
    monkeypatch.setattr(report, "SECTIONS", fake)
    code, text = report.buffered(lambda: report.body(object()))
    assert code == 0
    headings = [s[4:-4] for s in text.splitlines() if s.startswith("=== ")]
    assert headings == [name for name, _ in fake]
    assert seen == headings


def test_body_empty_if_conservation_breaks(monkeypatch, capsys):
    fake = [(name, lambda v, ex: ex.append(("broken", False))) for name, _ in report.SECTIONS]
    monkeypatch.setattr(report, "SECTIONS", fake)
    assert report.buffered(lambda: report.body(object())) == (1, "")
    assert "broken" in capsys.readouterr().err


def test_main_stdout_empty_without_input(monkeypatch, capsys):
    def missing():
        raise RuntimeError("rule_ref: the run is not in the cache")

    monkeypatch.setattr(report_b, "prepare", missing)
    assert report.main([]) == 1
    out = capsys.readouterr()
    assert out.out == "" and "not in the cache" in out.err


def test_narrative_assumptions_printed(capsys):
    report.narrative_section(None, [])
    out = capsys.readouterr().out
    for name in ("loose share", "Collection", "20%", "40%", "TRY 10", "TRY 20", "0.25"):
        assert name in out
    for key, value in report.NARRATIVE_ASSUMPTIONS.items():
        assert key in out and str(value) in out


# ------------------------------------------------------------- cache record (report_b)


def _meta(**extra):
    m = {"name": "k", "parameters": {}, "initial_buy_ratio": 1.0, "record": True, "types": {},
         "demand_seed": None, "operations_seed": 2026, "scale": "full", "n_days": None,
         "code": "code1", "data": ["lumoda-v4.duckdb", 1, 2], "versions": {"numpy": "2"}}
    m.update(extra)
    m["key"] = report_b.engine._digest({a: m[a] for a in report_b.KEY_FIELDS if a in m})
    return m


def test_record_problems():
    m = _meta()
    current = {"code": "code1", "data": ["lumoda-v4.duckdb", 1, 2], "versions": {"numpy": "2"}}
    assert report_b.record_problems(m, m["key"], current) == []
    assert report_b.record_problems(m, "other", current) == ["the key differs from the measured record in game.json"]
    assert report_b.record_problems(m, m["key"], {**current, "code": "code2"}) == ["code differs from today's"]
    broken = {**m, "parameters": {"x": 1}}
    assert "the digest of the meta fields does not give the key" in report_b.record_problems(broken, m["key"], current)


def test_cache_does_not_run_or_delete_a_missing_run(tmp_path):
    m = _meta()
    current = {a: m[a] for a in ("code", "data", "versions")}
    cache = report_b.Cache({"k": {"key": m["key"]}}, folder=tmp_path, current=current)
    with pytest.raises(RuntimeError, match="not in game.json"):
        cache.open("none")
    with pytest.raises(RuntimeError, match="not in the cache"):
        cache.open("k")
    d = tmp_path / f"k_{m['key'][:20]}"
    d.mkdir()
    (d / "meta.json").write_text(json.dumps({**m, "tables": ["sales"], "logs": []}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="files missing"):
        cache.open("k")
    assert d.exists()                                                  # unlike engine.run, it does not delete
    (d / "table_sales.parquet").write_bytes(b"")
    (d / "truth.parquet").write_bytes(b"")
    k = cache.open("k")
    assert k.meta["key"] == m["key"] and cache.opened == {"k"}


# ------------------------------------------------------------- diagnosis (report_b)


def _groups():
    product = pd.DataFrame({
        "product_id": ["C1-M", "C1-XS", "C2-M", "N1-M", "A1-STD"],
        "option_id": ["C1", "C1", "C2", "N1", "A1"],
        "line": ["Collection", "Collection", "Collection", "NOS", "Collection"],
        "season_code": ["AW25", "AW25", "AW25", "NOS", "SS25"],
        "wave": [2, 2, 1, 0, 3],
        "launch_date": pd.to_datetime(["2025-09-22", "2025-09-22", "2025-08-18", "2020-01-01", "2025-04-01"]),
        "size_set": ["Women's Alpha"] * 4 + ["One Size"],
        "size_order": [3, 1, 3, 3, 1],
    })
    return report_b.product_groups(product)


def test_product_groups_and_launch_group():
    g = _groups()
    assert g.loc["C1-M", "size_class"] == "core" and g.loc["C1-XS", "size_class"] == "edge"
    assert g.loc["A1-STD", "size_class"] == "one size"
    lab, inw = report_b.launch_group(g["line"], g["season_code"], g["launch_date"],
                                     np.full(len(g), np.datetime64("2025-10-27")))
    d = dict(zip(g.index, lab))
    assert d["C1-M"] == "launched in the window, 28+ days since launch" and d["C2-M"] == "AW25 wave 1"
    assert d["A1-STD"] == "earlier seasons" and d["N1-M"] == "NOS"
    assert list(inw) == [True, True, False, False, False]
    lab, _ = report_b.launch_group(g["line"], g["season_code"], g["launch_date"],
                                   np.full(len(g), np.datetime64("2025-10-01")))
    assert lab[0] == "launched in the window, 0–13 days since launch"


def test_diagnosis_table_totals_and_fields():
    truth = pd.DataFrame({
        "date": pd.to_datetime(["2025-09-25", "2025-10-20", "2025-11-30", "2025-09-02", "2025-12-01", "2025-09-03"]),
        "product_id": ["C1-M", "C1-XS", "C1-M", "C2-M", "N1-M", "A1-STD"],
        "demand": [3, 2, 1, 4, 5, 0], "own_sales": [3, 0, 1, 2, 5, 0], "unmet_demand": [0, 2, 0, 2, 0, 0]})
    t = report_b.diagnosis_table(truth, _groups())
    assert set(t["slice"]) == {"launch", "line_half", "line_size", "week"}
    for sl, part in t.groupby("slice"):
        assert part["demand"].sum() == 15 and part["demand_days"].sum() == 5 and part["available_days"].sum() == 4
        assert part["unmet_demand"].sum() == 4
    lan = t[t["slice"] == "launch"].set_index("group")
    assert lan.loc["launched in the window, 0–13 days since launch", "demand"] == 3          # day 3 since launch
    assert lan.loc["launched in the window, 28+ days since launch", "demand_days"] == 2
    assert bool(lan.loc["launched in the window, 28+ days since launch", "in_window"]) and not bool(lan.loc["NOS", "in_window"])
    assert lan.loc["NOS", "line"] == "NOS" and lan.loc["AW25 wave 1", "line"] == "Collection"
    half = t[t["slice"] == "line_half"]
    nos2 = half[(half["line"] == "NOS") & (half["half"] == "second")]
    assert len(nos2) == 1 and nos2["demand"].iloc[0] == 5
    assert half[(half["line"] == "Collection") & (half["half"] == "first")]["demand"].sum() == 9
    h = t[t["slice"] == "week"].set_index("week")
    assert h.loc[0, "demand"] == 4 and h.loc[0, "group"] == "week 01" and h.loc[12, "demand"] == 1 and h.loc[13, "demand"] == 5   # 30 Nov (day 90), 1 Dec (day 91)


def test_diagnosis_rows_in_the_turkish_order():
    """Slices: week < launch < line × size < line × half (the Turkish names hafta < lansman <
    line_beden < line_yari); groups as their Turkish labels sort: AW25 wave 1, the lines,
    launched by age, earlier seasons; the second half before the first; edge, one size, core."""
    truth = pd.DataFrame({
        "date": pd.to_datetime(["2025-09-25", "2025-10-20", "2025-11-30", "2025-09-02", "2025-12-01", "2025-09-03"]),
        "product_id": ["C1-M", "C1-XS", "C1-M", "C2-M", "N1-M", "A1-STD"],
        "demand": [3, 2, 1, 4, 5, 0], "own_sales": [3, 0, 1, 2, 5, 0], "unmet_demand": [0, 2, 0, 2, 0, 0]})
    t = report_b.diagnosis_table(truth, _groups())
    assert list(dict.fromkeys(t["slice"])) == ["week", "launch", "line_size", "line_half"]
    assert list(t[t["slice"] == "launch"]["group"]) == [
        "AW25 wave 1", "NOS", "launched in the window, 0–13 days since launch",
        "launched in the window, 28+ days since launch", "earlier seasons"]
    assert list(t[t["slice"] == "line_half"]["group"]) == [
        "Collection · second half of the window (weeks 10–18)", "Collection · first half of the window (weeks 1–9)",
        "NOS · second half of the window (weeks 10–18)"]
    assert list(t[t["slice"] == "line_size"]["group"]) == ["Collection · edge", "Collection · one size",
                                                           "Collection · core", "NOS · core"]
    assert report_b.sort_groups(["Outlet", "earlier seasons", "Basic", "AW25 wave 1"]) == [
        "AW25 wave 1", "Basic", "Outlet", "earlier seasons"]


def test_contribution_carries_the_group_fields():
    truth = pd.DataFrame({"date": pd.to_datetime(["2025-09-02", "2025-12-01"]), "product_id": ["C2-M", "N1-M"],
                          "demand": [4, 5], "own_sales": [2, 5], "unmet_demand": [2, 0]})
    t = report_b.diagnosis_table(truth, _groups())
    kk = report_b.group_contribution(t[t["slice"] == "line_half"], t[t["slice"] == "line_half"])
    assert set(kk.columns) >= {"line", "half", "contribution"} and (kk["contribution"] == 0).all()


def test_group_contribution_total_equals_the_gap():
    a = pd.DataFrame({"group": ["x", "y"], "demand_days": [60, 40], "available_days": [54, 20]})
    b = pd.DataFrame({"group": ["x", "y"], "demand_days": [61, 39], "available_days": [48, 19]})
    k = report_b.group_contribution(a, b)
    gap = 100 * (74 / 100 - 67 / 100)
    assert k["contribution"].sum() == pytest.approx(gap)
    assert k.set_index("group").loc["x", "avail_a"] == pytest.approx(90.0)
