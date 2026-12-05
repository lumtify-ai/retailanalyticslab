"""`initial_allocation.calibration`: share WAPE, the choice without runs (learn on SS23,
measure on SS24), the hold curve and the choice of the SS24 simulation; the two calibration
metrics of `initial_allocation.game`.

The test without runs uses test_learning's long toy world (GA SS23, GB SS24); the simulation
test a fake `run_fn` (the engine does not run)."""

import numpy as np
import pandas as pd
import pytest
from test_learning import GA, GB, S1, S2, S3, S4, history_tables, history_world

from initial_allocation import calibration, constants, learning, source
from initial_allocation.policy import Settings


def _share(rows):
    return pd.DataFrame(rows, columns=["option", "store", "share"])


def _demand(rows):
    return pd.DataFrame(rows, columns=["option", "store", "demand"])


# ---------------------------------------------------------------- share WAPE


def test_share_wape_example():
    share = _share([(0, 0, 0.7), (0, 1, 0.3)])
    truth = _demand([(0, 0, 5.0), (0, 1, 5.0)])
    assert calibration.share_wape(share, truth) == pytest.approx(0.2)


def test_share_wape_scale_free_and_weighted():
    """Share and demand normalise within the option; the options are averaged with the
    weight; a store without a truth (NaN) drops from the candidate set; a store without a
    share gets 0."""
    share = _share([(0, 0, 7.0), (0, 1, 3.0), (1, 0, 1.0), (1, 2, 5.0)])
    truth = _demand([(0, 0, 50.0), (0, 1, 50.0), (0, 2, np.nan), (1, 0, 2.0), (1, 1, 2.0)])
    # option 1: candidates {0, 1}; share {1, 0} -> {1, 0}; truth {0.5, 0.5} -> WAPE 0.5
    w = calibration.option_wape(share, truth)
    assert w.to_dict() == pytest.approx({0: 0.2, 1: 0.5})
    assert calibration.share_wape(share, truth) == pytest.approx(0.35)
    assert calibration.share_wape(share, truth, weight={0: 3.0, 1: 1.0}) == pytest.approx(0.275)


def test_share_wape_empty_share_counts_equal_and_option_without_demand_out():
    share = _share([(0, 0, 0.0), (0, 1, 0.0)])
    truth = _demand([(0, 0, 3.0), (0, 1, 1.0), (1, 0, 0.0), (1, 1, 0.0)])
    w = calibration.option_wape(share, truth)
    assert list(w.index) == [0] and w[0] == pytest.approx(0.25)


def test_spearman():
    assert calibration.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert calibration.spearman([1, 2, 3, np.nan], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert np.isnan(calibration.spearman([1, 1, 1], [1, 2, 3]))


# ---------------------------------------------------------------- hold curve


def test_uncertainty_t_o_mean_and_range():
    rng = np.random.default_rng(3)
    ids = [f"O{i}" for i in range(40)]
    u = pd.Series(rng.lognormal(0, 1, 40), index=ids)
    u.iloc[3] = np.nan                       # no measure: the mean option
    u.iloc[5] = 0.0
    weight = pd.Series(rng.integers(500, 5000, 40).astype(float), index=ids)
    tbar = constants.UNCERTAINTY_TBAR
    for gamma in (0.5, 1.0, 2.0):
        t = calibration.hold_curve(u, weight, gamma)
        assert list(t.index) == ids
        assert (t >= 0).all() and (t <= 2 * tbar + 1e-12).all()
        assert float((t * weight).sum() / weight.sum()) == pytest.approx(tbar, abs=1e-9)
        order = u.dropna().sort_values().index
        assert t[order].is_monotonic_increasing          # an uncertain option is held back more
        assert t.iloc[5] == 0.0
    assert (calibration.hold_curve(u, weight, 0.0) == tbar).all()
    # a steep curve hits the upper bound, the clipped share goes to the others
    steep = calibration.hold_curve(u, weight, 2.0)
    assert (steep == 2 * tbar).any()


def test_hold_curve_all_equal_or_zero():
    weight = pd.Series([1.0, 2.0, 3.0], index=list("abc"))
    for u in (pd.Series([2.0, 2.0, 2.0], index=list("abc")), pd.Series([0.0, 0.0, np.nan], index=list("abc"))):
        assert (calibration.hold_curve(u, weight, 1.0) == constants.UNCERTAINTY_TBAR).all()


# ---------------------------------------------------------------- choice rule


def test_choice_availability_tie_less_leftover():
    s = [{"name": "a", "availability": 80.0, "season_end_leftover_pct": 20.0},
         {"name": "b", "availability": 80.25, "season_end_leftover_pct": 25.0},
         {"name": "c", "availability": 79.97, "season_end_leftover_pct": 18.0},
         {"name": "d", "availability": 79.9, "season_end_leftover_pct": 5.0}]   # 0.35 points behind
    assert calibration.choice(s)["name"] == "c"
    assert calibration.choice(s[:2] + [{"name": "e", "availability": 81.0,
                                        "season_end_leftover_pct": 30.0}])["name"] == "e"


# ---------------------------------------------------------------- without runs


@pytest.fixture(scope="module")
def history():
    """test_learning's long toy world; with the store fields LightGBM reads."""
    w = history_world()
    w.stores = w.stores.assign(area_sqm=[600, 450, 300, 520, 800, 0], capacity=[6000, 4500, 3000, 5200, 8000, 0])
    return w, history_tables()


def test_decision_day_from_initial_allocation(history):
    w, t = history
    # GB's (SS24) initial allocation leaves two days before the launch (2024-03-18)
    assert calibration.decision_day(t, w, "SS24") == pd.Timestamp("2024-03-16")


def test_early_truth_ss24(history):
    w, t = history
    g = calibration.early_truth(t, w, "SS24")
    assert set(g["option"]) == {GB} and set(g["store"]) == {S1, S2, S3, S4}
    assert (g["demand"] > 0).all() and (g["in_stock_days"] > 0).all()
    # cutoff 2024-06-02 (R5) included: the matrices to 2024-06-03, the same result as with every table
    assert source.early_cutoff(w, "SS24") == pd.Timestamp("2024-06-02")
    s, f = source.daily_matrices(t, w, pd.Timestamp("2024-06-03"))
    direct = learning.early_demand(s, f, source.build_map(w), w, np.array([GB]), learning.first_arrivals(t, w))
    pd.testing.assert_frame_equal(g, direct)


def test_without_runs_sees_only_ss23(history):
    """When the rows after the SS24 decision day (SS24's whole flow) are broken, what is learnt
    and the choice are the same (the true share given separately: not measured from the broken
    data)."""
    w, t = history
    truth = calibration.early_truth(t, w, "SS24")
    before = calibration.without_runs(t, w, truth=truth)
    decision = calibration.decision_day(t, w, "SS24")
    broken = {name: df.copy() for name, df in t.items()}
    for name in ("sales", "stock"):
        d = broken[name]
        after = d["date"] >= decision
        assert after.any()
        d.loc[after, "units"] = d.loc[after, "units"] * 7 + 3
    sv = broken["shipment"]
    after = (sv["arrival_date"] >= decision).to_numpy()
    sv.loc[after, "units"] = sv.loc[after, "units"] * 5 + 1
    after_run = calibration.without_runs(broken, w, truth=truth)

    assert before.decision_day == decision
    assert (before.min_count, before.forecast_parameters, before.uncertainty_measure, before.source) == (
        after_run.min_count, after_run.forecast_parameters, after_run.uncertainty_measure, after_run.source)
    # Lumoda's realised SS24 share is a context row (SS24's own decision, not learning)
    def learnt(c):
        return c.table[~((c.table["stage"] == "base") & (c.table["candidate"] == "lumoda")).to_numpy()]

    pd.testing.assert_frame_equal(learnt(before), learnt(after_run))
    assert before.index.identity == after_run.index.identity
    assert before.forecaster.identity == after_run.forecaster.identity
    pd.testing.assert_series_equal(before.uncertainty, after_run.uncertainty)
    # only SS23 was learnt
    assert before.index.option.tolist() == [GA]


def test_without_runs_grid_and_choice(history):
    w, t = history
    c = calibration.without_runs(t, w)
    tab = c.table
    assert sorted(tab.loc[tab["stage"] == "lookalike", "min_count"].astype(int)) == list(calibration.MIN_COUNT_GRID)
    fc = tab[tab["stage"] == "forecast"]
    assert len(fc) == len(calibration.NUM_LEAVES) * len(calibration.MIN_CHILD_SAMPLES)
    assert set(c.forecast_parameters) == set(calibration.forecast.DEFAULTS)
    chosen = tab[tab["chosen"]]
    assert set(chosen["stage"]) == {"lookalike", "forecast", "uncertainty"}
    # the smallest WAPE in every chosen stage (the largest Spearman under uncertainty)
    for stage in ("lookalike", "forecast"):
        a = tab[tab["stage"] == stage]
        assert chosen.loc[chosen["stage"] == stage, "wape"].iloc[0] == a["wape"].min()
    assert c.uncertainty_measure in calibration.UNCERTAINTY_MEASURES
    assert c.source in ("lookalike", "forecast")
    assert list(c.uncertainty.index) == list(c.weight.index) == ["OPT-GB"]


# ---------------------------------------------------------------- simulation


class _FakeRun:
    """Fixed metrics by name; keeps the spec of every call."""

    def __init__(self, metrics):
        self.metrics = metrics
        self.calls = []

    def __call__(self, name, spec):
        self.calls.append((name, spec))
        b, k = self.metrics.get(name, (50.0, 50.0))
        return {"availability": b, "season_end_leftover_pct": k}


def _offline():
    ids = ["O1", "O2", "O3"]
    return calibration.Offline(
        min_count=5, forecast_parameters={**calibration.forecast.DEFAULTS, "num_leaves": 63, "min_child_samples": 100},
        uncertainty_measure="lookalike_spread",
        table=pd.DataFrame(), source="lookalike", decision_day=pd.Timestamp("2024-02-09"), index=None,
        forecaster=None, uncertainty=pd.Series([0.2, 0.5, 1.0], index=ids),
        weight=pd.Series([1000.0, 2000.0, 1500.0], index=ids))


def test_simulation_window_ss24():
    run = _FakeRun({
        "cal_lookalike_capped": (70.0, 30.0), "cal_lookalike_uncapped": (69.0, 20.0),
        "cal_forecast_capped": (71.2, 28.0), "cal_forecast_uncapped": (71.0, 25.0),   # a tie: less leftover
        "cal_uncertainty_g0.5": (68.0, 30.0), "cal_uncertainty_g1": (68.5, 31.0),
        "cal_uncertainty_g2": (68.3, 29.0),
    })
    s = calibration.simulation(run, _offline())
    assert all(t.settings.season == constants.CALIBRATION_SEASON == "SS24" for _, t in run.calls)
    names = [a for a, _ in run.calls]
    arms = [a for a, t in run.calls if t.arm != "lumoda"]
    assert len(arms) == 7 and len(set(names)) == len(names)
    assert names[0] == "lumoda"                    # the reference: the published world (cached)
    assert (s.cap, s.uncertainty_base, s.gamma) == (False, "forecast", 2.0)
    unc = [t for _, t in run.calls if t.arm == "uncertainty"]
    assert {t.gamma for t in unc} == set(calibration.GAMMA_GRID)
    for t in unc:
        assert t.base == "forecast" and t.settings.cap is False
        assert set(t.t_o) == {"O1", "O2", "O3"}
        mean = sum(t.t_o[o] * w for o, w in _offline().weight.items()) / _offline().weight.sum()
        assert mean == pytest.approx(constants.UNCERTAINTY_TBAR)
    first4 = [t for _, t in run.calls if t.arm in ("lookalike", "forecast")]
    assert all(t.settings.hold == 0.0 for t in first4)
    assert {(t.arm, t.settings.cap) for t in first4} == {(k, v) for k in ("lookalike", "forecast")
                                                         for v in (True, False)}
    assert len(s.table) == 8 and s.table["chosen"].sum() == 2


def test_calibration_arm_parameters():
    t = calibration.CalibrationArm("uncertainty", Settings(season="SS24", cap=False), base="lookalike", gamma=1.0,
                                   t_o={"O1": 0.3})
    p = t.parameters()
    assert p["block"] == "calibration" and p["arm"] == "uncertainty" and p["gamma"] == 1.0
    assert p["base"] == "lookalike"


# ---------------------------------------------------------------- JSON


def test_json_round_trip(tmp_path):
    c = _offline()
    s = calibration.Simulation(cap=True, gamma=1.0, uncertainty_base="lookalike",
                               table=pd.DataFrame([{"name": "x", "availability": 1.0, "chosen": True}]))
    path = calibration.write(c, s, tmp_path / "k.json", total_seconds=1.5)
    d = calibration.read(path)
    assert d["min_count"] == 5 and d["cap"] is True and d["gamma"] == 1.0
    assert d["forecast_parameters"] == {**calibration.forecast.DEFAULTS, "num_leaves": 63,
                                        "min_child_samples": 100}
    assert d["uncertainty_measure"] == "lookalike_spread" and d["uncertainty_base"] == "lookalike"
    assert d["season"] == "SS24" and d["decision_day"] == "2024-02-09" and d["total_seconds"] == 1.5
    assert d["grid"]["min_count"] == list(calibration.MIN_COUNT_GRID) and d["at_grid_edge"] == []
    assert d["uncertainty_spearman"] is None and d["gamma_availability_range_pts"] is None


def test_json_uncertainty_strength_and_edge_choice(tmp_path):
    """The chosen measure's Spearman, the range of the γ runs and the choice at the grid edge
    are explicit in the JSON."""
    c = _offline()
    c = calibration.Offline(**{**c.__dict__, "min_count": max(calibration.MIN_COUNT_GRID), "table": pd.DataFrame([
        {"stage": "uncertainty", "candidate": "lookalike_spread", "spearman": 0.05, "chosen": False},
        {"stage": "uncertainty", "candidate": "lookalike_forecast_divergence", "spearman": 0.11, "chosen": True}])})
    s = calibration.Simulation(cap=True, gamma=2.0, uncertainty_base="forecast", table=pd.DataFrame([
        {"stage": "cap", "availability": 60.0, "season_end_leftover_pct": 30.0},
        {"stage": "gamma", "availability": 75.70, "season_end_leftover_pct": 24.59},
        {"stage": "gamma", "availability": 75.74, "season_end_leftover_pct": 24.56}]))
    d = calibration.read(calibration.write(c, s, tmp_path / "k.json"))
    assert d["uncertainty_spearman"] == pytest.approx(0.11)
    assert d["gamma_availability_range_pts"] == pytest.approx(0.04)
    assert d["gamma_leftover_range_pts"] == pytest.approx(0.03)
    assert d["at_grid_edge"] == ["min_count"]


# ---------------------------------------------------------------- the game's calibration metrics


def _truth(rows):
    df = pd.DataFrame(rows, columns=["date", "store_id", "product_id", "demand", "own_sales"])
    df["date"] = pd.to_datetime(df["date"])
    return df


def _ship(rows):
    df = pd.DataFrame(rows, columns=["date", "arrival_date", "source", "destination", "product_id", "units", "type"])
    for c in ("date", "arrival_date"):
        df[c] = pd.to_datetime(df[c])
    return df


def test_calibration_metrics_toy(world):
    """In the toy world on SS25 Collection (A, B, X): availability in the physical stores,
    from the option's initial allocation arrival to its exit (excluded); season-end leftover =
    the outlet transfer at the exit + the physical cells' recall ÷ (received initial buy +
    RPT). The metrics moved to `metrics` in Task 8 (one definition): Task 7's numbers stay
    the same (the DC extra is 0 without a DC snapshot after the exit)."""
    from initial_allocation import metrics as game_metrics
    from initial_allocation import source

    h = source.build_map(world)
    opt = source.game_options(world, "SS25")
    truth = _truth([
        ("2025-02-10", "S1", "OPT-A-1", 2, 2),      # in stock
        ("2025-02-11", "S1", "OPT-A-1", 1, 0),      # out of stock
        ("2025-02-12", "S2", "OPT-A-2", 1, 1),      # in stock
        ("2025-02-10", "ONL", "OPT-A-1", 5, 0),     # online: out
        ("2025-02-09", "S1", "OPT-A-1", 1, 0),      # before the first arrival: out
        ("2025-08-25", "S1", "OPT-A-1", 1, 0),      # the exit day: out
        ("2025-02-10", "S1", "OPT-GA-1", 1, 0),     # another season: out
        ("2025-02-10", "SO", "OPT-C-1", 1, 0),      # outlet store, Outlet line: out
    ])
    ship = _ship([
        ("2025-02-08", "2025-02-10", "DC", "S1", "OPT-A-1", 6, "initial_allocation"),
        ("2025-02-08", "2025-02-11", "DC", "S2", "OPT-A-2", 6, "initial_allocation"),
        ("2025-08-25", "2025-08-26", "S1", "SO", "OPT-A-1", 10, "outlet_transfer"),
        ("2025-08-25", "2025-08-26", "DC", "SO", "OPT-A-2", 20, "outlet_transfer"),
        ("2025-08-27", "2025-08-28", "S1", "DC", "OPT-A-1", 3, "recall"),
        ("2025-11-17", "2025-11-18", "SO", "DC", "OPT-A-1", 15, "recall"),   # end of the outlet window
        ("2023-08-28", "2023-08-29", "S1", "SO", "OPT-GA-1", 9, "outlet_transfer"),   # another season
    ])
    orders = pd.DataFrame({
        "order_id": ["PO1", "PO1", "PO2", "PO3", "PO4"],
        "type": ["initial", "initial", "repeat", "repeat", "initial"],
        "option_id": ["OPT-A", "OPT-A", "OPT-A", "OPT-A", "OPT-GA"],
        "actual_delivery": pd.to_datetime(["2025-01-20", "2025-01-20", "2025-04-01", None, "2023-01-20"]),
        "units": [100, 100, 50, 40, 999]})
    quality = pd.DataFrame({"order_id": ["PO1", "PO2", "PO4"], "defective": [20, 5, 7]})

    assert game_metrics.availability(truth, ship, world, h, opt) == pytest.approx(100 * 2 / 3)
    assert game_metrics.season_end_leftover_pct(ship, orders, quality, world, h, opt) == pytest.approx(100 * 33 / 225)
    # a DC snapshot before the exit does not enter the extra (if the run did not reach the exit, extra 0)
    dc = pd.DataFrame({"date": pd.to_datetime(["2025-08-24"]), "product_id": ["OPT-A-1"], "units": [50]})
    assert game_metrics.season_end_leftover_pct(ship, orders, quality, world, h, opt, dc) == pytest.approx(100 * 33 / 225)
